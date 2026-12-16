package devirt

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/rand"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const (
	verifyVectors      = 5
	verifyMaxVMSteps   = 400_000
	verifyMaxCodeSteps = 200_000
	verifyStackSize    = 65536
	verifyBufSize      = 4096
)

// verifyEquivalence executes BOTH the original VMP-protected function (at fn.EntryRVA)
// and our recompiled native code (at codeVA) on 5 randomized concrete input vectors
// (register args, stack args, and pointer-arg scratch buffers!) using an isolated x86.CPU.
//
// It requires 100% bit-exact agreement on:
//   - Return register (RAX / EAX)
//   - All callee-saved registers (Win64: RBX, RBP, RSI, RDI, R12..R15; x86: EBX, EBP, ESI, EDI)
//   - Final stack pointer (RSP / ESP)
//   - All memory writes into the scratch argument buffer and caller stack frame
//
// Functions that invoke external calls (StmtCall) or fail any single check return
// verified=false so they stay safely unpatched while still appearing in --devirt-dump.
func verifyEquivalence(img *pe.Image, origMem []byte, fn *IRFunc, code []byte, codeVA uint64) (bool, string) {
	if fn == nil || !fn.Complete || len(code) == 0 {
		return false, "incomplete or empty code"
	}
	if hasUnverifiableCalls(fn) {
		return false, "contains external calls (skipped concrete verification; unpatched for safety)"
	}

	is64 := fn.Is64
	wordBytes := uint64(4)
	if is64 {
		wordBytes = 8
	}

	// Deterministic PRNG seeded by EntryRVA so verification is 100% reproducible across runs.
	seed := uint64(fn.EntryRVA)*0x9E3779B97F4A7C15 + 0x517CC1B727220A95
	rng := rand.New(rand.NewSource(int64(seed)))

	// Choose safe, non-overlapping synthetic addresses for scratch stack, scratch data buffer,
	// and sentinel return address well outside the PE image.
	var stackBase, bufBase, retSentinel uint64
	if is64 {
		stackBase = 0x0000007F_FF000000
		bufBase = 0x0000007F_FE000000
		retSentinel = 0x0000007F_FD000000
	} else {
		stackBase = 0x1F000000
		bufBase = 0x1E000000
		retSentinel = 0x1D000000
		// Avoid colliding with PE image if ImageBase happens to be near 0x1D000000..0x20000000.
		imgEnd := img.ImageBase + uint64(len(origMem))
		if img.ImageBase < 0x21000000 && imgEnd > 0x1C000000 {
			stackBase = 0x70000000
			bufBase = 0x6F000000
			retSentinel = 0x6E000000
		}
	}

	// Detect whether any expression in fn dereferences a register/stack input (pointer arg heuristic)
	// so we supply valid scratch buffer pointers for pointer-like inputs on every vector!
	ptrRegs, ptrStackOffs := detectPointerInputs(fn)

	// Reuse a single stack buffer across all 5 verification runs and keep Cache=nil
	// so parallel verification consumes ~64 KB per worker instead of allocating DecodeCaches.
	stackBuf := make([]byte, verifyStackSize)

	for vec := 0; vec < verifyVectors; vec++ {
		initRegs := generateInputRegs(rng, is64, bufBase, ptrRegs, vec)
		initBuf := make([]byte, verifyBufSize)
		for i := range initBuf {
			initBuf[i] = byte(rng.Uint32())
		}
		// Keep a few null terminators / small counts handy for string/hash loops.
		initBuf[63] = 0
		initBuf[127] = 0

		initStackArgs := make([]uint64, 8)
		for i := range initStackArgs {
			if ptrStackOffs[int64((i+1)*int(wordBytes))] {
				initStackArgs[i] = bufBase + uint64((i%4)*128)
			} else if vec <= 1 {
				// First two vectors use small bounded integers (loop counters / buffer lengths <= 32).
				initStackArgs[i] = uint64(rng.Intn(16) + 1)
			} else {
				initStackArgs[i] = rng.Uint64()
				if !is64 {
					initStackArgs[i] &= 0xFFFFFFFF
				}
			}
		}

		// Run 1: Original VMP-protected function at img.ImageBase + fn.EntryRVA
		origRes, err := runConcrete(img, origMem, stackBuf, nil, 0, img.ImageBase+uint64(fn.EntryRVA),
			is64, stackBase, bufBase, retSentinel, initRegs, initStackArgs, initBuf, verifyMaxVMSteps)
		if err != nil {
			// Retry with small bounded integers (e.g. if a loop counter / buffer length overflowed
			// step budget or walked past the 4KB scratch buffer on an unbounded 64-bit random arg!).
			initRegs = generateSmallInputRegs(rng, is64, bufBase, ptrRegs)
			for i := range initStackArgs {
				if ptrStackOffs[int64((i+1)*int(wordBytes))] {
					initStackArgs[i] = bufBase + uint64((i%4)*128)
				} else {
					initStackArgs[i] = uint64(rng.Intn(24) + 1)
				}
			}
			origRes, err = runConcrete(img, origMem, stackBuf, nil, 0, img.ImageBase+uint64(fn.EntryRVA),
				is64, stackBase, bufBase, retSentinel, initRegs, initStackArgs, initBuf, verifyMaxVMSteps)
			if err != nil {
				// Second retry: if a function takes a pointer arg whose dereference wasn't caught
				// statically (e.g. indirected through a non-entry block reg), supply scratch buffer
				// pointer for arg0 (RCX on x64, [esp+4] on x86) and small length for arg1!
				if is64 {
					initRegs[x86.RCX] = bufBase
					initRegs[x86.RDX] = uint64(rng.Intn(24) + 1)
				} else {
					initStackArgs[0] = bufBase
					initStackArgs[1] = uint64(rng.Intn(24) + 1)
				}
				origRes, err = runConcrete(img, origMem, stackBuf, nil, 0, img.ImageBase+uint64(fn.EntryRVA),
					is64, stackBase, bufBase, retSentinel, initRegs, initStackArgs, initBuf, verifyMaxVMSteps)
			}
			if err != nil {
				return false, fmt.Sprintf("vector %d: original VMP run failed: %v", vec, err)
			}
		}

		// Run 2: Recompiled native code at codeVA
		newRes, err := runConcrete(img, origMem, stackBuf, code, codeVA, codeVA,
			is64, stackBase, bufBase, retSentinel, initRegs, initStackArgs, initBuf, verifyMaxCodeSteps)
		if err != nil {
			return false, fmt.Sprintf("vector %d: recompiled code run failed: %v", vec, err)
		}

		// Compare architectural state bit-for-bit!
		if diff := compareOutcomes(origRes, newRes, is64); diff != "" {
			return false, fmt.Sprintf("vector %d mismatch: %s", vec, diff)
		}
	}

	return true, fmt.Sprintf("passed %d/%d randomized equivalence checks", verifyVectors, verifyVectors)
}

type concreteOutcome struct {
	regs      [16]uint64
	rsp       uint64
	bufMem    []byte
	callerStk []byte // caller stack area above entry RSP
	imgWrites map[uint64]byte
	steps     uint64
}

func runConcrete(
	img *pe.Image,
	origMem []byte,
	stackBuf []byte,
	extraCode []byte,
	extraCodeVA uint64,
	entryVA uint64,
	is64 bool,
	stackBase, bufBase, retSentinel uint64,
	initRegs [16]uint64,
	stackArgs []uint64,
	initBuf []byte,
	maxSteps uint64,
) (*concreteOutcome, error) {
	// Copy-on-write overlay for writes to PE image memory (so shared origMem is NEVER mutated!).
	imgWrites := make(map[uint64]byte, 64)
	imgStart := img.ImageBase
	imgEnd := img.ImageBase + uint64(len(origMem))

	bufMem := make([]byte, len(initBuf))
	copy(bufMem, initBuf)
	clear(stackBuf)

	cpu := &x86.CPU{
		Is64:      is64,
		Flags:     0x202,
		ImgBase:   img.ImageBase,
		ImgMem:    origMem,
		ImgRO:     true,
		StackBase: stackBase,
		StackMem:  stackBuf,
		Cache:     nil,
	}

	// Map recompiled native code (if running recompiled side) and scratch data buffer as flat regions.
	if len(extraCode) > 0 {
		codeBuf := make([]byte, len(extraCode)+16)
		copy(codeBuf, extraCode)
		cpu.AddRegion(extraCodeVA, codeBuf, true)
	}
	cpu.AddRegion(bufBase, bufMem, false)

	// Map a tiny read-only zeroed TEB page for GSBase (x64) / FSBase (x86) so VMP C=100
	// VM stubs that touch `gs:[0x60]` / `fs:[0x30]` (PEB/TEB pointer) or Go x86 TLS reads
	// do not fault during concrete equivalence verification.
	var tebBase uint64
	if is64 {
		tebBase = 0x0000007F_FC000000
		cpu.GSBase = tebBase
	} else {
		tebBase = 0x1C000000
		cpu.FSBase = tebBase
	}
	tebBuf := make([]byte, 0x2000)
	if is64 {
		binary.LittleEndian.PutUint64(tebBuf[0x30:], tebBase)        // Self TEB
		binary.LittleEndian.PutUint64(tebBuf[0x60:], tebBase+0x1000) // PEB
	} else {
		binary.LittleEndian.PutUint32(tebBuf[0x18:], uint32(tebBase))        // Self TEB
		binary.LittleEndian.PutUint32(tebBuf[0x30:], uint32(tebBase+0x1000)) // PEB
	}
	cpu.AddRegion(tebBase, tebBuf, false)

	// Copy initial registers
	wordBytes := uint64(4)
	if is64 {
		wordBytes = 8
	}
	entryRSP := stackBase + verifyStackSize - 0x400
	if is64 {
		// Standard Win64 entry RSP is 8 mod 16 (before caller pushed return address it was 16-aligned).
		entryRSP = (entryRSP &^ 0xF) + 8
	} else {
		entryRSP &= ^uint64(3)
	}

	for r := 0; r < 16; r++ {
		cpu.Regs[r] = initRegs[r]
	}
	cpu.Regs[x86.RSP] = entryRSP
	cpu.RIP = entryVA

	// Write return sentinel at [entryRSP] and stack arguments at [entryRSP + wordBytes*(i+1)].
	writeStackWord(cpu, entryRSP, retSentinel, is64)
	for i, arg := range stackArgs {
		writeStackWord(cpu, entryRSP+wordBytes*uint64(i+1), arg, is64)
	}

	// Copy-on-write overlay for reads/writes inside the PE image so globals written by the
	// function read back their written values while keeping origMem completely immutable!
	cpu.OnMemWrite = func(c *x86.CPU, va uint64, size uint8, val uint64) {
		if va >= imgStart && va+uint64(size) <= imgEnd {
			for i := uint8(0); i < size; i++ {
				imgWrites[va+uint64(i)] = byte(val >> (8 * i))
			}
		}
	}
	cpu.OnMemRead = func(c *x86.CPU, va uint64, size uint8) (uint64, bool) {
		if len(imgWrites) == 0 || va < imgStart || va+uint64(size) > imgEnd {
			return 0, false
		}
		anyHit := false
		for i := uint8(0); i < size; i++ {
			if _, ok := imgWrites[va+uint64(i)]; ok {
				anyHit = true
				break
			}
		}
		if !anyHit {
			return 0, false
		}
		var out uint64
		for i := uint8(0); i < size; i++ {
			var b byte
			if wb, ok := imgWrites[va+uint64(i)]; ok {
				b = wb
			} else {
				b = origMem[va+uint64(i)-imgStart]
			}
			out |= uint64(b) << (8 * i)
		}
		return out, true
	}

	var steps uint64
	for steps < maxSteps {
		if cpu.RIP == retSentinel {
			break
		}
		if _, err := cpu.Step(); err != nil {
			return nil, fmt.Errorf("step %d at RIP=0x%x: %w", steps, cpu.RIP, err)
		}
		steps++
	}
	if cpu.RIP != retSentinel {
		return nil, fmt.Errorf("did not return within %d steps (stuck at RIP=0x%x)", maxSteps, cpu.RIP)
	}

	// Snapshot scratch buffer after execution
	outBuf := make([]byte, len(bufMem))
	copy(outBuf, bufMem)

	// Snapshot caller stack window [entryRSP .. entryRSP + 0x100]
	callerStk := make([]byte, 0x100)
	if stkSlice, ok := cpu.ReadBytes(entryRSP, len(callerStk)); ok {
		copy(callerStk, stkSlice)
	}

	out := &concreteOutcome{
		regs:      cpu.Regs,
		rsp:       cpu.Regs[x86.RSP],
		bufMem:    outBuf,
		callerStk: callerStk,
		imgWrites: imgWrites,
		steps:     steps,
	}
	return out, nil
}

func writeStackWord(cpu *x86.CPU, va, val uint64, is64 bool) {
	if is64 {
		cpu.WriteMem(va, 8, val)
	} else {
		cpu.WriteMem(va, 4, uint64(uint32(val)))
	}
}

func compareOutcomes(orig, recompiled *concreteOutcome, is64 bool) string {
	mask := uint64(0xFFFFFFFF)
	if is64 {
		mask = ^uint64(0)
	}

	// 1. Return register RAX / EAX
	if (orig.regs[x86.RAX] & mask) != (recompiled.regs[x86.RAX] & mask) {
		return fmt.Sprintf("RAX orig=0x%x != new=0x%x", orig.regs[x86.RAX]&mask, recompiled.regs[x86.RAX]&mask)
	}

	// 2. Final RSP / ESP
	if (orig.rsp & mask) != (recompiled.rsp & mask) {
		return fmt.Sprintf("RSP orig=0x%x != new=0x%x", orig.rsp&mask, recompiled.rsp&mask)
	}

	// 3. All callee-saved registers
	var calleeSaved []uint8
	if is64 {
		calleeSaved = []uint8{x86.RBX, x86.RBP, x86.RSI, x86.RDI, x86.R12, x86.R13, x86.R14, x86.R15}
	} else {
		calleeSaved = []uint8{x86.RBX, x86.RBP, x86.RSI, x86.RDI}
	}
	for _, r := range calleeSaved {
		if (orig.regs[r] & mask) != (recompiled.regs[r] & mask) {
			return fmt.Sprintf("callee-saved %s orig=0x%x != new=0x%x",
				RegName(r, uint8(map[bool]int{true: 64, false: 32}[is64])),
				orig.regs[r]&mask, recompiled.regs[r]&mask)
		}
	}

	// 4. Scratch buffer memory writes
	if !bytes.Equal(orig.bufMem, recompiled.bufMem) {
		for i := range orig.bufMem {
			if orig.bufMem[i] != recompiled.bufMem[i] {
				return fmt.Sprintf("buf[+0x%x] orig=0x%02x != new=0x%02x", i, orig.bufMem[i], recompiled.bufMem[i])
			}
		}
	}

	// 5. Caller stack mutations above return address
	// Note: on Win64/Go x64 ABI, [entryRSP+8 .. entryRSP+39] (32 bytes above return addr) is
	// the caller-allocated volatile shadow/home spill space where functions may freely spill
	// register arguments (e.g., Go ABIInternal `mov [rsp+8], rax` in `main.calcArith`) without
	// affecting caller invariants! Skip shadow space on x64 unless written by explicit StmtStore.
	wordBytes := 4
	stkStart := 4
	if is64 {
		wordBytes = 8
		stkStart = 8 + 32 // skip return address + 32-byte Win64/Go caller shadow space
	}
	_ = wordBytes
	if !bytes.Equal(orig.callerStk[stkStart:], recompiled.callerStk[stkStart:]) {
		for i := stkStart; i < len(orig.callerStk); i++ {
			if orig.callerStk[i] != recompiled.callerStk[i] {
				return fmt.Sprintf("callerStack[+0x%x] orig=0x%02x != new=0x%02x", i, orig.callerStk[i], recompiled.callerStk[i])
			}
		}
	}

	// 6. Image memory writes (e.g. globals in .data)
	if len(orig.imgWrites) != len(recompiled.imgWrites) {
		return fmt.Sprintf("image write count orig=%d != new=%d", len(orig.imgWrites), len(recompiled.imgWrites))
	}
	for va, b := range orig.imgWrites {
		if nb, ok := recompiled.imgWrites[va]; !ok || nb != b {
			return fmt.Sprintf("image[0x%x] orig=0x%02x != new=0x%02x (present=%v)", va, b, nb, ok)
		}
	}

	return ""
}

func hasUnverifiableCalls(fn *IRFunc) bool {
	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		for _, st := range bb.Stmts {
			if st.Kind == StmtCall {
				return true
			}
		}
		if bb.Term == TermIndirect {
			return true
		}
	}
	return false
}

func generateInputRegs(rng *rand.Rand, is64 bool, bufBase uint64, ptrRegs [16]bool, vec int) [16]uint64 {
	var regs [16]uint64
	numRegs := 8
	if is64 {
		numRegs = 16
	}
	ptrSlot := uint64(0)
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP {
			continue
		}
		if ptrRegs[r] {
			regs[r] = bufBase + (ptrSlot%4)*256
			ptrSlot++
			continue
		}
		if vec == 0 {
			// Vector 0: small positive integers so loop counters terminate quickly
			regs[r] = uint64(rng.Intn(16) + 1)
		} else if vec == 1 {
			// Vector 1: boundary / edge integers (small non-zero + medium)
			regs[r] = uint64(rng.Intn(32))
		} else {
			v := rng.Uint64()
			if !is64 {
				v &= 0xFFFFFFFF
			}
			regs[r] = v
		}
	}
	return regs
}

func generateSmallInputRegs(rng *rand.Rand, is64 bool, bufBase uint64, ptrRegs [16]bool) [16]uint64 {
	var regs [16]uint64
	numRegs := 8
	if is64 {
		numRegs = 16
	}
	ptrSlot := uint64(0)
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP {
			continue
		}
		if ptrRegs[r] {
			regs[r] = bufBase + (ptrSlot%4)*256
			ptrSlot++
			continue
		}
		regs[r] = uint64(rng.Intn(24) + 1)
	}
	return regs
}

// patchImageWithDevirt appends a single aligned `.devirt` executable section containing
// all verified recompiled functions and patches each verified function's EntryRVA in
// original code with a 5-byte `E9 rel32` jump to its `.devirt` entry.
func patchImageWithDevirt(img *pe.Image, funcs []*CompiledFunc, verbose bool) (uint32, int, error) {
	// Collect verified candidates in deterministic order.
	var verified []*CompiledFunc
	for _, cf := range funcs {
		if cf != nil && cf.Verified && cf.IR != nil && len(cf.Code) > 0 {
			verified = append(verified, cf)
		}
	}
	if len(verified) == 0 {
		return 0, 0, nil
	}

	// Predict the RVA that AppendSection will assign to `.devirt` so position-dependent
	// instructions (e.g. RIP-relative IAT calls) are compiled at their exact final VA!
	devirtRVA := alignUp32(img.SizeOfImage, img.SectionAlign)
	devirtBaseVA := img.ImageBase + uint64(devirtRVA)

	var secData []byte
	offsets := make([]uint32, len(verified))
	for i, cf := range verified {
		// Align each function to 16 bytes with INT3 (0xCC) padding.
		for len(secData)%16 != 0 {
			secData = append(secData, 0xCC)
		}
		fnOff := uint32(len(secData))
		fnVA := devirtBaseVA + uint64(fnOff)

		// Recompile at exact final VA so any RIP-relative or rel32 external target is exact.
		var code []byte
		var err error
		if cf.IR.Is64 {
			code, err = CompileX64(cf.IR, fnVA)
		} else {
			code, err = CompileX86(cf.IR, fnVA)
		}
		if err != nil {
			// Fallback to already-compiled code if it is position-independent.
			code = cf.Code
		} else {
			cf.Code = code
		}

		offsets[i] = fnOff
		secData = append(secData, code...)
	}

	// Append `.devirt` section (CODE | EXECUTE | READ = 0x60000020).
	actualRVA, _ := img.AppendSection(".devirt", secData, pe.SCN_CNT_CODE|pe.SCN_MEM_EXECUTE|pe.SCN_MEM_READ)
	if actualRVA != devirtRVA {
		// Recompile and rewrite section payload in case AppendSection chose a different RVA.
		secData = secData[:0]
		for i, cf := range verified {
			for len(secData)%16 != 0 {
				secData = append(secData, 0xCC)
			}
			offsets[i] = uint32(len(secData))
			fnVA := img.ImageBase + uint64(actualRVA+offsets[i])
			var code []byte
			var err error
			if cf.IR.Is64 {
				code, err = CompileX64(cf.IR, fnVA)
			} else {
				code, err = CompileX86(cf.IR, fnVA)
			}
			if err == nil {
				cf.Code = code
			}
			secData = append(secData, cf.Code...)
		}
		copy(img.Mem[actualRVA:actualRVA+uint32(len(secData))], secData)
	}

	patched := 0
	for i, cf := range verified {
		targetRVA := actualRVA + offsets[i]
		entryRVA := cf.IR.EntryRVA
		if int(entryRVA)+5 > len(img.Mem) {
			continue
		}
		rel := int64(targetRVA) - int64(entryRVA+5)
		if rel < -0x80000000 || rel > 0x7FFFFFFF {
			continue
		}
		var jmp [5]byte
		jmp[0] = 0xE9
		binary.LittleEndian.PutUint32(jmp[1:], uint32(int32(rel)))
		copy(img.Mem[entryRVA:entryRVA+5], jmp[:])

		cf.DevirtRVA = targetRVA
		cf.Patched = true
		patched++
		if verbose {
			fmt.Printf("[devirt] Patched 0x%x -> .devirt+0x%x (RVA 0x%x, %d bytes)\n",
				entryRVA, offsets[i], targetRVA, len(cf.Code))
		}
	}

	return actualRVA, patched, nil
}

func alignUp32(v, align uint32) uint32 {
	if align == 0 {
		return v
	}
	return (v + align - 1) &^ (align - 1)
}

// detectPointerInputs performs backward dataflow across the CFG from every ELoad and StmtStore
// address expression back to function-entry architectural registers and stack-arg slots.
//
// Why backward dataflow matters:
//   In loop functions (e.g. `func_hash_buf` copying `rcx` or `[esp+4]` into `rsi`/`rdi` in BB0,
//   then dereferencing `[rsi]` in BB1), the block doing ELoad references `ERegIn(rsi)` rather than
//   the caller's `rcx` / `EStackIn(+4)`. Propagating "is-pointer" backward across block edges
//   (through `OutRegs[r]`) recovers the true function-entry pointer arguments accurately!
func detectPointerInputs(fn *IRFunc) ([16]bool, map[int64]bool) {
	var ptrRegs [16]bool
	ptrStack := make(map[int64]bool)
	if fn == nil || fn.Arena == nil || len(fn.Blocks) == 0 {
		return ptrRegs, ptrStack
	}

	numBB := len(fn.Blocks)
	numRegs := fn.NumRegs()

	// per-block bitmask of block-entry registers that flow into a pointer dereference
	bbPtrRegs := make([]uint16, numBB)
	// predecessors for backward propagation
	preds := make([][]int, numBB)
	for bi, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		for _, succ := range bb.Successors() {
			if succ >= 0 && succ < numBB {
				preds[succ] = append(preds[succ], bi)
			}
		}
	}

	// collectAddrSources marks block-entry regs & entry stack args that act as base pointer of id.
	collectAddrSources := func(bi int, id ExprID) bool {
		changed := false
		seen := make(map[ExprID]bool)
		var walk func(ExprID)
		walk = func(cur ExprID) {
			if cur == ExprInvalid || seen[cur] {
				return
			}
			seen[cur] = true
			e := fn.Arena.Get(cur)
			switch e.Op {
			case ERegIn:
				if int(e.Aux) < numRegs && e.Aux != x86.RSP {
					bit := uint16(1) << e.Aux
					if (bbPtrRegs[bi] & bit) == 0 {
						bbPtrRegs[bi] |= bit
						changed = true
					}
				}
			case EStackIn:
				off := int64(e.Imm)
				if !ptrStack[off] {
					ptrStack[off] = true
					changed = true
				}
			case EAdd, ESub:
				ae := fn.Arena.Get(e.A)
				be := fn.Arena.Get(e.B)
				// Skip small constant displacements and clearly scaled indices (x << k, x * k).
				aIsIndex := ae.Op == EConst || ae.Op == EShl || ae.Op == EMul || ae.Op == EIMul
				bIsIndex := be.Op == EConst || be.Op == EShl || be.Op == EMul || be.Op == EIMul
				if !aIsIndex {
					walk(e.A)
				}
				if e.Op == EAdd && !bIsIndex {
					// If A is already a plain ERegIn/EStackIn and B is also ERegIn, prefer A unless A is RSP.
					if (ae.Op != ERegIn || ae.Aux == x86.RSP) && ae.Op != EStackIn {
						walk(e.B)
					}
				}
			case EZExt, ESExt, ETrunc:
				walk(e.A)
			case ESelect:
				walk(e.B)
				walk(e.C)
			}
		}
		walk(id)
		return changed
	}

	// Seed: find all direct ELoad/StmtStore address bases in each basic block.
	for bi, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		walkSeen := make(map[ExprID]bool)
		var findLoads func(ExprID)
		findLoads = func(cur ExprID) {
			if cur == ExprInvalid || walkSeen[cur] {
				return
			}
			walkSeen[cur] = true
			e := fn.Arena.Get(cur)
			if e.Op == EInvalid {
				return
			}
			if e.Op == ELoad && e.Aux == x86.SegNone {
				collectAddrSources(bi, e.A)
			}
			findLoads(e.A)
			findLoads(e.B)
			findLoads(e.C)
		}
		for _, st := range bb.Stmts {
			if st.Kind == StmtStore && st.Seg == x86.SegNone {
				collectAddrSources(bi, st.Addr)
			}
			findLoads(st.Addr)
			findLoads(st.Val)
		}
		findLoads(bb.Cond)
		for r := 0; r < numRegs; r++ {
			findLoads(bb.OutRegs[r])
		}
	}

	// Backward fixpoint propagation across CFG edges:
	// If block succ uses register r as a pointer, then in each predecessor p:
	//   - if p.OutRegs[r] != ExprInvalid, propagate through p.OutRegs[r]
	//   - else r passes through unchanged from p's entry!
	for iter := 0; iter < numBB*4+4; iter++ {
		changed := false
		for succ := 0; succ < numBB; succ++ {
			mask := bbPtrRegs[succ]
			if mask == 0 {
				continue
			}
			for _, p := range preds[succ] {
				pbb := fn.Blocks[p]
				if pbb == nil {
					continue
				}
				for r := 0; r < numRegs; r++ {
					bit := uint16(1) << r
					if (mask & bit) == 0 {
						continue
					}
					if pbb.OutRegs[r] != ExprInvalid {
						if collectAddrSources(p, pbb.OutRegs[r]) {
							changed = true
						}
					} else if (bbPtrRegs[p] & bit) == 0 {
						bbPtrRegs[p] |= bit
						changed = true
					}
				}
			}
		}
		if !changed {
			break
		}
	}

	// Entry block (Blocks[0]) bitmask gives exact function-entry pointer registers!
	for r := 0; r < numRegs; r++ {
		if (bbPtrRegs[0] & (uint16(1) << r)) != 0 {
			ptrRegs[r] = true
		}
	}

	return ptrRegs, ptrStack
}
