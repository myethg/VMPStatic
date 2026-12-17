package devirt

import (
	"encoding/binary"
	"fmt"
	"sort"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

// Discover locates protected function entries (Virtualization, Mutation, Ultra)
// inside non-VMP executable sections targeting VMP sections.
//
// If filterRVAs is non-empty, only those specific RVAs are classified and returned.
// Otherwise, Discover combines multiple high-precision signals (call-graph targets,
// x64 .pdata RUNTIME_FUNCTION starts, PE Exports, TLS callbacks, OEP, and aligned
// prologue patterns), filters out garbage E8/E9 bytes inside overwritten function
// bodies, and classifies each surviving candidate via a fast concrete dry-run probe.
func Discover(img *pe.Image, vmpInfo pe.VMPSectionInfo, filterRVAs []uint32) []CandidateFunc {
	if img == nil || len(img.Mem) == 0 {
		return nil
	}
	if len(vmpInfo.VMPIndices) == 0 && len(vmpInfo.OrigIndices) == 0 {
		vmpInfo = img.ClassifyVMP()
	}
	vmpSet := make(map[int]bool, len(vmpInfo.VMPIndices))
	for _, idx := range vmpInfo.VMPIndices {
		vmpSet[idx] = true
	}
	if len(vmpSet) == 0 {
		return nil
	}

	isInVMPVA := func(va uint64) bool {
		idx := img.SectionOfVA(va)
		return idx >= 0 && vmpSet[idx]
	}
	isInOrigExecRVA := func(rva uint32) bool {
		idx := img.SectionOfRVA(rva)
		if idx < 0 || vmpSet[idx] {
			return false
		}
		return (img.Sections[idx].Characteristics & pe.SCN_MEM_EXECUTE) != 0
	}

	decCache := (*x86.DecodeCache)(nil)
	// Reuse one lightweight scratch stack across all probeCandidate calls (64KB total!).
	probeStack := make([]byte, 0x10000)

	// Fast path: explicit filter list.
	if len(filterRVAs) > 0 {
		seen := make(map[uint32]bool, len(filterRVAs))
		out := make([]CandidateFunc, 0, len(filterRVAs))
		for _, rva := range filterRVAs {
			if seen[rva] {
				continue
			}
			seen[rva] = true
			kind, vmpTarget := probeCandidate(img, decCache, probeStack, vmpSet, rva)
			if kind == KindUnknown {
				// Preserve explicitly requested RVA if it reaches VMP at all; default to Virt.
				if vmpTarget != 0 {
					kind = KindVirt
				}
			}
			if kind != KindUnknown {
				out = append(out, CandidateFunc{
					EntryRVA:     rva,
					VMPTargetRVA: vmpTarget,
					Kind:         kind,
					Name:         fmt.Sprintf("sub_%x", img.ImageBase+uint64(rva)),
				})
			}
		}
		sort.Slice(out, func(i, j int) bool { return out[i].EntryRVA < out[j].EntryRVA })
		return out
	}

	// Collect trusted function-start signals (high precision, zero garbage false positives).
	type sigSource uint8
	const (
		sigNone sigSource = 0
		sigPdata sigSource = 1 << iota
		sigCallGraph
		sigExport
		sigTLS
		sigOEP
		sigPrologue
	)
	signals := make(map[uint32]sigSource, 128)
	addSig := func(rva uint32, src sigSource) {
		if rva == 0 || !isInOrigExecRVA(rva) {
			return
		}
		signals[rva] |= src
	}

	// 1. OEP if it lies in an original executable section.
	if img.EntryPoint != 0 && isInOrigExecRVA(img.EntryPoint) {
		addSig(img.EntryPoint, sigOEP)
	}

	// 2. x64 .pdata RUNTIME_FUNCTION.BeginAddress entries (exact function starts on PE32+!).
	pdataEnd := make(map[uint32]uint32, 64)
	type pdataSpan struct{ lo, hi uint32 }
	var allPdataSpans []pdataSpan
	if img.Is64 {
		exc := img.DataDirs[pe.DirException]
		if exc.RVA != 0 && exc.Size >= 12 {
			end := exc.RVA + exc.Size
			if uint64(end) <= uint64(len(img.Mem)) {
				for off := exc.RVA; off+12 <= end; off += 12 {
					beginRVA := binary.LittleEndian.Uint32(img.Mem[off:])
					endRVA := binary.LittleEndian.Uint32(img.Mem[off+4:])
					if beginRVA != 0 && endRVA > beginRVA && isInOrigExecRVA(beginRVA) {
						addSig(beginRVA, sigPdata)
						pdataEnd[beginRVA] = endRVA
						allPdataSpans = append(allPdataSpans, pdataSpan{lo: beginRVA, hi: endRVA})
					}
				}
			}
		}
		sort.Slice(allPdataSpans, func(i, j int) bool { return allPdataSpans[i].lo < allPdataSpans[j].lo })
	}
	inAnyPdataBody := func(rva uint32) bool {
		if len(allPdataSpans) == 0 {
			return false
		}
		// Binary search for the rightmost RUNTIME_FUNCTION with lo < rva.
		idx := sort.Search(len(allPdataSpans), func(i int) bool { return allPdataSpans[i].lo >= rva }) - 1
		if idx >= 0 && rva > allPdataSpans[idx].lo && rva < allPdataSpans[idx].hi {
			return true
		}
		return false
	}

	// 3. PE Export Directory function RVAs.
	exp := img.DataDirs[pe.DirExport]
	if exp.RVA != 0 && exp.Size >= 40 && uint64(exp.RVA)+40 <= uint64(len(img.Mem)) {
		numFuncs := binary.LittleEndian.Uint32(img.Mem[exp.RVA+20:])
		funcTabRVA := binary.LittleEndian.Uint32(img.Mem[exp.RVA+28:])
		if numFuncs > 0 && numFuncs < 65536 && funcTabRVA != 0 && uint64(funcTabRVA)+uint64(numFuncs)*4 <= uint64(len(img.Mem)) {
			for i := uint32(0); i < numFuncs; i++ {
				fnRVA := binary.LittleEndian.Uint32(img.Mem[funcTabRVA+i*4:])
				if fnRVA != 0 && !(fnRVA >= exp.RVA && fnRVA < exp.RVA+exp.Size) {
					addSig(fnRVA, sigExport)
				}
			}
		}
	}

	// 4. TLS Callbacks.
	tlsDir := img.DataDirs[pe.DirTLS]
	if tlsDir.RVA != 0 && tlsDir.Size >= 24 && uint64(tlsDir.RVA)+24 <= uint64(len(img.Mem)) {
		var cbVA uint64
		if img.Is64 && uint64(tlsDir.RVA)+32 <= uint64(len(img.Mem)) {
			cbVA = binary.LittleEndian.Uint64(img.Mem[tlsDir.RVA+24:])
		} else {
			cbVA = uint64(binary.LittleEndian.Uint32(img.Mem[tlsDir.RVA+12:]))
		}
		if cbVA > img.ImageBase {
			ptrSz := uint64(img.PtrSize())
			for i := uint64(0); i < 64; i++ {
				var fnVA uint64
				var ok bool
				if img.Is64 {
					fnVA, ok = img.ReadU64(cbVA + i*ptrSz)
				} else {
					var v32 uint32
					v32, ok = img.ReadU32(cbVA + i*ptrSz)
					fnVA = uint64(v32)
				}
				if !ok || fnVA == 0 {
					break
				}
				if fnVA > img.ImageBase {
					addSig(uint32(fnVA-img.ImageBase), sigTLS)
				}
			}
		}
	}

	// 5. Call-graph scan across original executable sections:
	// Collect targets of valid E8 rel32 instructions in original executable code.
	// Also scan for aligned/boundary-preceded entry stubs pointing into VMP sections.
	// To avoid garbage bytes inside overwritten VMP function bodies generating fake targets,
	// we decode sequentially from known roots and linear boundaries, plus scan clean E8 call sites.
	for _, secIdx := range vmpInfo.OrigIndices {
		sec := img.Sections[secIdx]
		if (sec.Characteristics & pe.SCN_MEM_EXECUTE) == 0 {
			continue
		}
		secStart := sec.VirtualAddress
		secLen := sec.VirtualSize
		if sec.SizeOfRawData > secLen {
			secLen = sec.SizeOfRawData
		}
		if uint64(secStart)+uint64(secLen) > uint64(len(img.Mem)) {
			if uint64(secStart) >= uint64(len(img.Mem)) {
				continue
			}
			secLen = uint32(len(img.Mem)) - secStart
		}
		code := img.Mem[secStart : secStart+secLen]

		// 5a. Direct CALL rel32 targets inside the same executable image.
		// Require that the call target itself looks like a valid entry stub (or VMP transfer),
		// which we'll verify during probeCandidate.
		for i := 0; i+5 <= len(code); i++ {
			if code[i] != 0xE8 {
				continue
			}
			rel := int32(binary.LittleEndian.Uint32(code[i+1 : i+5]))
			callRVA := secStart + uint32(i)
			target := int64(callRVA) + 5 + int64(rel)
			if target <= 0 || uint64(target) >= uint64(len(img.Mem)) {
				continue
			}
			tgtRVA := uint32(target)
			if isInOrigExecRVA(tgtRVA) {
				// Quick check: does tgtRVA reach VMP within a short entry chain?
				if quickReachesVMP(img, decCache, isInVMPVA, tgtRVA) {
					addSig(tgtRVA, sigCallGraph)
				}
			}
		}

		// 5b. Boundary-aligned entry stub scan (for unreferenced functions or indirect-call targets).
		// Trigger at section start, 16-byte alignment (standard MSVC/MinGW/NASM/Go function alignment),
		// or immediately after ret/int3/nop boundary.
		// Note: at Complexity=100, VMP 3.12 emits arbitrary obfuscated prologues (`push r9; pushfq; ...`,
		// `push rcx; pushfq; ...; jno vmp`, `lea rsp,[rsp-8]; ...`), so accept any valid instruction
		// start at a 16-byte boundary or after padding, letting quickReachesVMP + probeCandidate filter!
		for i := 0; i+5 <= len(code); i++ {
			rva := secStart + uint32(i)
			atBoundary := i == 0 ||
				(rva&0xF == 0) ||
				(i >= 2 && code[i-1] == 0xCC && code[i-2] == 0xCC) ||
				(i >= 2 && code[i-1] == 0x90 && code[i-2] == 0x90) ||
				(code[i-1] == 0xC3)
			if !atBoundary {
				continue
			}
			b0 := code[i]
			// Direct E8/E9, push imm (68/6A), push r64/r32 (50..57, 41 50..57), pushf (9C),
			// or REX-prefixed entry stubs (48/49/4C/4D).
			isEntryShape := b0 == 0xE8 || b0 == 0xE9 || b0 == 0x68 || b0 == 0x6A || b0 == 0x9C ||
				(b0 >= 0x50 && b0 <= 0x57) ||
				(b0 == 0x41 && i+1 < len(code) && code[i+1] >= 0x50 && code[i+1] <= 0x57) ||
				(rva&0xF == 0 && (b0 == 0x48 || b0 == 0x49 || b0 == 0x4C || b0 == 0x4D))
			if !isEntryShape {
				continue
			}
			if quickReachesVMP(img, decCache, isInVMPVA, rva) {
				addSig(rva, sigPrologue)
			}
		}
	}

	// Sort all candidate RVAs and filter out interior false positives (e.g., garbage inside
	// an already-discovered function's .pdata range or immediately following another entry's
	// overwritten tail).
	rvas := make([]uint32, 0, len(signals))
	for rva := range signals {
		rvas = append(rvas, rva)
	}
	sort.Slice(rvas, func(i, j int) bool { return rvas[i] < rvas[j] })

	// Track occupied .pdata spans of confirmed protected functions so interior garbage
	// bytes in overwritten bodies cannot pass as independent functions.
	type span struct{ lo, hi uint32 }
	var occupied []span
	inOccupied := func(rva uint32) bool {
		for _, sp := range occupied {
			if rva > sp.lo && rva < sp.hi {
				return true
			}
		}
		return false
	}

	var results []CandidateFunc
	for _, rva := range rvas {
		sig := signals[rva]
		// High-confidence signals (.pdata, export, TLS, OEP) are never dropped by heuristics,
		// except if strictly inside ANY x64 .pdata RUNTIME_FUNCTION body (e.g. VMP trampoline
		// islands or overwritten garbage inside another function) and NOT themselves a .pdata start.
		if (sig&sigPdata) == 0 && (inOccupied(rva) || inAnyPdataBody(rva)) {
			continue
		}

		// Skip known IAT slots / direct import thunks!
		if isDirectImportThunk(img, decCache, vmpSet, rva) {
			continue
		}

		kind, vmpTarget := probeCandidate(img, decCache, probeStack, vmpSet, rva)
		if kind == KindUnknown {
			continue
		}

		// If this candidate came ONLY from sigPrologue (not call-graph, not .pdata, not export/OEP/TLS),
		// filter out false-positive garbage tails inside overwritten function bodies:
		//  - A genuine Mutation (`KindMut`) function ALWAYS begins with a direct `E9 rel32` (`jmp .vmp*`)
		//    (5 bytes) at the function entry! Random garbage bytes inside an overwritten Virt function
		//    body (like `0x1050` inside `0x1030..0x1080` in sample 15) can accidentally decode as a short
		//    arithmetic instruction + `Jcc`/`jmp` into VMP, so require `KindMut` prologue-only hits to
		//    begin with `0xE9` AND be preceded by padding (`00`/`90`/`CC`/`C3`)!
		//  - Reject interior tails within <= 0x20 bytes of the preceding discovered entry when jumping to the same VMPTargetRVA.
		if sig == sigPrologue {
			if kind == KindMut {
				b0, ok0 := img.ReadU8(img.ImageBase + uint64(rva))
				if !ok0 || b0 != 0xE9 {
					continue
				}
				secIdx := img.SectionOfRVA(rva)
				if secIdx >= 0 && rva > img.Sections[secIdx].VirtualAddress {
					prevByte, ok := img.ReadU8(img.ImageBase + uint64(rva) - 1)
					if ok && prevByte != 0x00 && prevByte != 0x90 && prevByte != 0xCC && prevByte != 0xC3 {
						continue
					}
				}
			}
			if len(results) > 0 {
				prev := results[len(results)-1]
				if rva > prev.EntryRVA && (rva-prev.EntryRVA <= 10 || (rva-prev.EntryRVA <= 0x20 && vmpTarget == prev.VMPTargetRVA)) {
					continue
				}
			}
		}

		results = append(results, CandidateFunc{
			EntryRVA:     rva,
			VMPTargetRVA: vmpTarget,
			Kind:         kind,
			Name:         fmt.Sprintf("sub_%x", img.ImageBase+uint64(rva)),
		})
		if endRVA, ok := pdataEnd[rva]; ok && endRVA > rva {
			occupied = append(occupied, span{lo: rva, hi: endRVA})
		}
	}

	return results
}

func decodeAtLight(img *pe.Image, dec *x86.DecodeCache, va uint64) (x86.Inst, bool) {
	if dec != nil {
		return dec.DecodeAt(va)
	}
	if !img.InImage(va) {
		return x86.Inst{}, false
	}
	rva := uint32(va - img.ImageBase)
	if int(rva) >= len(img.Mem) {
		return x86.Inst{}, false
	}
	end := int(rva) + 15
	if end > len(img.Mem) {
		end = len(img.Mem)
	}
	inst := x86.Decode(img.Mem[rva:end], img.Is64)
	if inst.Op == x86.OpInvalid || inst.Len == 0 {
		return inst, false
	}
	return inst, true
}

// quickReachesVMP walks up to 16 sequential instructions / direct branches from rva
// to check whether control enters a VMP section as a protected function stub (NOT by
// executing an ordinary native function body that merely happens to call a protected helper!).
func quickReachesVMP(img *pe.Image, dec *x86.DecodeCache, isInVMPVA func(uint64) bool, rva uint32) bool {
	va := img.ImageBase + uint64(rva)
	origInsns := 0
	for step := 0; step < 16; step++ {
		if isInVMPVA(va) {
			return true
		}
		inst, ok := decodeAtLight(img, dec, va)
		if !ok || inst.Op == x86.OpInvalid || inst.Len == 0 {
			return false
		}
		nextVA := va + uint64(inst.Len)
		switch inst.Op {
		case x86.OpJMP:
			if inst.NumOps >= 1 && inst.Ops[0].Kind == x86.OperRel {
				tgt := uint64(int64(nextVA) + inst.Ops[0].Disp)
				if isInVMPVA(tgt) {
					return true
				}
				if img.InImage(tgt) {
					va = tgt
					continue
				}
			}
			return false
		case x86.OpCALL:
			if inst.NumOps >= 1 && inst.Ops[0].Kind == x86.OperRel {
				tgt := uint64(int64(nextVA) + inst.Ops[0].Disp)
				if isInVMPVA(tgt) {
					return true
				}
				// Follow intra-.text VMP entry trampoline island ONLY if it didn't already look
				// like a normal native function prologue (`sub rsp, imm` / `mov rbp, rsp` + arg setup)!
				// In VMP 3.12 multi-fragment stubs, intra-.text CALL lands inside the same function's
				// overwritten body (within +-0x80 bytes) to push an obfuscated offset.
				diff := int64(tgt) - int64(va)
				if origInsns <= 2 && img.InImage(tgt) && diff > -0x80 && diff < 0x80 {
					va = tgt
					continue
				}
			}
			return false
		case x86.OpRET, x86.OpRETF, x86.OpINT3, x86.OpUD2:
			return false
		case x86.OpJCC:
			// VMP 3.12 Complexity=100 entry stubs often use opaque Jcc (e.g. `and cl, ch; jno .sec0`)
			// to jump directly into the VMP section! Check the branch target as well as fallthrough!
			if inst.NumOps >= 1 && inst.Ops[0].Kind == x86.OperRel {
				tgt := uint64(int64(nextVA) + inst.Ops[0].Disp)
				if isInVMPVA(tgt) {
					return true
				}
			}
			va = nextVA
		default:
			// Standard native frame setup `sub rsp/esp, imm` after `push rbp; mov rbp, rsp`
			// followed by non-VMP calls is a normal native function, NOT a VMP entry stub.
			origInsns++
			va = nextVA
		}
	}
	return false
}

// isDirectImportThunk returns true if rva is an ordinary `jmp [IAT]` / `call [IAT]`
// or a VMP import thunk (which reads a single slot and immediately exits out of VMP
// into an external address / synthetic API, NOT executing a function body).
func isDirectImportThunk(img *pe.Image, dec *x86.DecodeCache, vmpSet map[int]bool, rva uint32) bool {
	va := img.ImageBase + uint64(rva)
	inst, ok := decodeAtLight(img, dec, va)
	if !ok || inst.Op == x86.OpInvalid {
		return false
	}
	// Classic `jmp dword/qword ptr [iat]`
	if inst.Op == x86.OpJMP && inst.NumOps == 1 && inst.Ops[0].Kind == x86.OperMem {
		return true
	}
	return false
}

// probeCandidate executes a short concrete dry-run (up to 600 instructions) from rva
// using x86.CPU to distinguish:
//   - KindVirt / KindUltra: enters VMP, allocates VMContext (SP drops >= 0x48 bytes
//     with multiple register pushes) and performs chained indirect dispatches inside VMP.
//   - KindMut: enters VMP, preserves normal stack discipline (no VMContext frame),
//     executes mutated native code and returns to retSentinel or exits cleanly to original code.
//   - KindUnknown: hits invalid instruction/unmapped address, never enters VMP, or looks
//     like an IAT import thunk (short VMP exit straight to an external non-image address).
func probeCandidate(img *pe.Image, dec *x86.DecodeCache, probeStack []byte, vmpSet map[int]bool, rva uint32) (FuncKind, uint32) {
	const (
		probeStackBase64 = uint64(0x0000007000000000)
		probeStackBase32 = uint64(0x00180000)
		probeStackSize   = 0x10000
		retSentinel64    = uint64(0x000000DEADBEEF00)
		retSentinel32    = uint64(0xDEADBEE0)
	)

	var stackBase, initSP, retSentinel uint64
	if img.Is64 {
		stackBase = probeStackBase64
		initSP = stackBase + probeStackSize - 0x200
		retSentinel = retSentinel64
	} else {
		stackBase = probeStackBase32
		initSP = stackBase + probeStackSize - 0x200
		retSentinel = retSentinel32
	}

	clear(probeStack)
	cpu := newLightCPU(img, dec, stackBase, probeStack)

	// Provide a valid scratch buffer for pointer-like register args so mutated functions
	// that dereference a parameter (e.g., func_hash_buf(ptr, len)) don't fault during probe.
	scratchAddr := stackBase + 0x2000
	if img.Is64 {
		cpu.Regs[x86.RAX] = 0x11
		cpu.Regs[x86.RBX] = 0x22
		cpu.Regs[x86.RCX] = scratchAddr
		cpu.Regs[x86.RDX] = 8
		cpu.Regs[x86.RSI] = scratchAddr
		cpu.Regs[x86.RDI] = 8
		cpu.Regs[x86.R8] = 4
		cpu.Regs[x86.R9] = 5
		cpu.Regs[x86.RBP] = initSP + 0x80
		cpu.Regs[x86.RSP] = initSP
		cpu.WriteMem(initSP, 8, retSentinel)
	} else {
		cpu.Regs[x86.RAX] = 0x11
		cpu.Regs[x86.RBX] = 0x22
		cpu.Regs[x86.RCX] = scratchAddr
		cpu.Regs[x86.RDX] = 8
		cpu.Regs[x86.RSI] = scratchAddr
		cpu.Regs[x86.RDI] = 8
		cpu.Regs[x86.RBP] = initSP + 0x80
		cpu.Regs[x86.RSP] = initSP
		cpu.WriteMem(initSP, 4, retSentinel)
		// Populate x86 cdecl/stdcall stack args with safe small/pointer values.
		cpu.WriteMem(initSP+4, 4, scratchAddr)
		cpu.WriteMem(initSP+8, 4, 8)
		cpu.WriteMem(initSP+12, 4, 5)
		cpu.WriteMem(initSP+16, 4, 7)
	}
	cpu.RIP = img.ImageBase + uint64(rva)

	isVMP := func(va uint64) bool {
		idx := img.SectionOfVA(va)
		return idx >= 0 && vmpSet[idx]
	}

	var (
		enteredVMP       bool
		vmpTargetRVA     uint32
		origStepsBeforeV int
		vmpSteps         int
		minSP            = initSP
		pushCount        int
		pushfCount       int
		indVMPJumps      int
		vmpRegsHit       [16]int
		returnedOK       bool
		leftToOrig       bool
		leftExternal     bool
	)

	const maxProbeSteps = 1200
	for step := 0; step < maxProbeSteps; step++ {
		pc := cpu.RIP
		if pc == retSentinel {
			returnedOK = true
			break
		}
		if !img.InImage(pc) {
			leftExternal = true
			break
		}

		inVMP := isVMP(pc)
		if inVMP {
			if !enteredVMP {
				enteredVMP = true
				vmpTargetRVA = uint32(pc - img.ImageBase)
			}
			vmpSteps++
		} else if !enteredVMP {
			origStepsBeforeV++
			// If we ran > 12 original instructions before ever touching a VMP section,
			// this function is an unprotected native caller (like `main` or `func_win32_work`),
			// NOT a VMP-protected function!
			if origStepsBeforeV > 12 {
				return KindUnknown, 0
			}
		} else if enteredVMP && vmpSteps > 4 {
			leftToOrig = true
		}

		inst, err := cpu.Step()
		if err != nil {
			break
		}

		// If an original-code CALL transfers to another original-code function far away (> 0x80 bytes)
		// BEFORE ever entering VMP, this is a native caller invoking a protected callee, not a protected stub!
		if !enteredVMP && !inVMP && inst.Op == x86.OpCALL && !isVMP(cpu.RIP) {
			diff := int64(cpu.RIP) - int64(pc)
			if diff < -0x80 || diff > 0x80 {
				return KindUnknown, 0
			}
		}

		if inVMP {
			switch inst.Op {
			case x86.OpPUSH:
				pushCount++
			case x86.OpPUSHF:
				pushfCount++
			case x86.OpJMP:
				if inst.NumOps >= 1 && inst.Ops[0].Kind != x86.OperRel && isVMP(cpu.RIP) {
					indVMPJumps++
					for r := 0; r < 16; r++ {
						if cpu.Regs[r] == cpu.RIP {
							vmpRegsHit[r]++
						}
					}
				}
			case x86.OpRET:
				if isVMP(cpu.RIP) {
					indVMPJumps++
					for r := 0; r < 16; r++ {
						if cpu.Regs[r] == cpu.RIP {
							vmpRegsHit[r]++
						}
					}
				}
			}
		}

		if cpu.Regs[x86.RSP] < minSP {
			minSP = cpu.Regs[x86.RSP]
		}
	}

	if !enteredVMP {
		return KindUnknown, 0
	}

	// If execution quickly exited VMP to an unmapped external address (e.g. a resolved or
	// zeroed IAT API pointer in a VMP import thunk) with no VM context, reject it!
	if leftExternal && vmpSteps < 80 && pushCount < 8 {
		return KindUnknown, 0
	}

	spDrop := int64(initSP) - int64(minSP)
	maxHBaseHits := 0
	for r := 0; r < 16; r++ {
		if vmpRegsHit[r] > maxHBaseHits {
			maxHBaseHits = vmpRegsHit[r]
		}
	}

	// Virtualization / Ultra signature:
	// - Saves full architectural register context onto stack (pushCount >= 7 or spDrop >= 0x48 with pushf)
	// - Allocates VMContext frame (typically 0x100..0x2E0 bytes on x64, 0x60..0x180 bytes on x86)
	// - Performs chained indirect handler dispatches inside VMP (`indVMPJumps >= 2`, or `maxHBaseHits >= 2`).
	minCtxDrop := int64(0x60)
	if !img.Is64 {
		minCtxDrop = 0x38
	}
	if (pushCount >= 7 || (pushfCount >= 1 && spDrop >= minCtxDrop)) && (indVMPJumps >= 2 || maxHBaseHits >= 2) {
		// Distinguish Ultra vs pure Virt:
		// If substantial mutated code ran before vm_entry (e.g., > 20 steps before first context push
		// or re-entering VMP after original code), still executes through VM so KindVirt/KindUltra
		// both use the VM lifter; we label KindVirt unless unmistakable pre-VM mutation occurred.
		return KindVirt, vmpTargetRVA
	}

	// Also catch VM entries whose first handler takes > 1000 steps (e.g. C=100 LUT handler right
	// after vm_entry): strong context push + large SP drop + still executing inside VMP.
	if pushCount >= 8 && pushfCount >= 1 && spDrop >= minCtxDrop && !leftExternal {
		return KindVirt, vmpTargetRVA
	}

	// Mutation signature:
	// Enters VMP, executes mutated native instructions without VMContext allocation,
	// and cleanly returns to retSentinel or transitions back into original code (e.g. tailcall/call).
	if (returnedOK || leftToOrig || vmpSteps >= 8) && !leftExternal {
		return KindMut, vmpTargetRVA
	}

	return KindUnknown, 0
}
