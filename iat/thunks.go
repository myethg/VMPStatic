package iat

import (
	"encoding/binary"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const (
	// VMP 3.12 import thunks are ~55-85 native mutated instructions.
	// Allow headroom for heavier mutation while bailing out quickly on VM entry loops.
	thunkMaxSteps = 600

	// Per-worker isolated stack configuration.
	thunkStackSize = 4096
	thunkStackBase64 = uint64(0x0000700000000000)
	thunkStackBase32 = uint64(0x10000000)
	thunkStackInitOff = 0x800 // 2KB below for pushes, 2KB above for pops/sentinels

	// Sentinel values placed on stack above the initial SP to detect JMP/prefix pop depth.
	stackSentinel0_64 = uint64(0xDEADBEEF11111111)
	stackSentinel1_64 = uint64(0xDEADBEEF22222222)
	stackSentinel2_64 = uint64(0xDEADBEEF33333333)
	stackSentinel0_32 = uint64(0xDEADBEEF)
	stackSentinel1_32 = uint64(0xCAFEBABE)
	stackSentinel2_32 = uint64(0xBAADF00D)
)

// thunkCandidate represents an E8 rel32 (or legacy E9 rel32) inside an original
// executable section targeting a VMP section.
type thunkCandidate struct {
	opRVA    uint32
	thunkRVA uint32
	opcode   byte   // 0xE8 or 0xE9
	secStart uint32 // start RVA of the containing section
	secEnd   uint32 // end RVA (exclusive) of the containing section
}

// addrRange represents a half-open [start, end) RVA range.
type addrRange struct {
	start uint32
	end   uint32
}

func inRanges(rva uint32, ranges []addrRange) bool {
	for _, r := range ranges {
		if rva >= r.start && rva < r.end {
			return true
		}
	}
	return false
}

// sectionRVAEnd returns the effective virtual end RVA of a section clamped to memLen.
func sectionRVAEnd(sec pe.Section, memLen uint32) uint32 {
	sz := sec.VirtualSize
	if sec.SizeOfRawData > sz {
		sz = sec.SizeOfRawData
	}
	if sec.VirtualAddress >= memLen {
		return memLen
	}
	if sz > memLen-sec.VirtualAddress {
		return memLen
	}
	return sec.VirtualAddress + sz
}

// isOrigCodeSection returns true if section idx should be scanned for protected import sites.
func isOrigCodeSection(sec pe.Section) bool {
	if (sec.Characteristics & pe.SCN_MEM_EXECUTE) != 0 {
		return true
	}
	name := strings.ToLower(strings.TrimRight(sec.Name, "\x00"))
	return name == ".text" || name == ".code" || name == "code"
}

// ResolveImportThunks scans all original executable sections for protected import sites
// targeting VMP sections, micro-emulates each thunk in parallel using a shared read-only
// image slice and per-worker isolated stacks, classifies SiteCall/SiteJmp/SiteMov (+ DstReg),
// verifies exact SiteRVA & SiteLen, and deduplicates overlapping false positives.
//
// Returns (resolvedSites sorted by SiteRVA, unresolvedThunkCount, error).
func ResolveImportThunks(img *pe.Image, env *x86.WinEnv, vmpInfo pe.VMPSectionInfo, workers int) ([]ResolvedSite, int, error) {
	if img == nil || env == nil || env.CPU == nil {
		return nil, 0, nil
	}
	if len(vmpInfo.VMPIndices) == 0 {
		return nil, 0, nil
	}

	imgMem := env.CPU.ImgMem
	if len(imgMem) == 0 {
		imgMem = img.Mem
	}
	memLen := uint32(len(imgMem))
	if memLen == 0 {
		return nil, 0, nil
	}

	// Build VMP section RVA ranges and lookup set.
	vmpSet := make(map[int]bool, len(vmpInfo.VMPIndices))
	vmpRanges := make([]addrRange, 0, len(vmpInfo.VMPIndices))
	for _, idx := range vmpInfo.VMPIndices {
		if idx < 0 || idx >= len(img.Sections) {
			continue
		}
		vmpSet[idx] = true
		s := img.Sections[idx]
		end := sectionRVAEnd(s, memLen)
		if end > s.VirtualAddress {
			vmpRanges = append(vmpRanges, addrRange{start: s.VirtualAddress, end: end})
		}
	}
	if len(vmpRanges) == 0 {
		return nil, 0, nil
	}

	// Determine original executable sections to scan.
	origCodeIndices := make([]int, 0, len(img.Sections))
	if len(vmpInfo.OrigIndices) > 0 {
		for _, idx := range vmpInfo.OrigIndices {
			if idx < 0 || idx >= len(img.Sections) || vmpSet[idx] {
				continue
			}
			if isOrigCodeSection(img.Sections[idx]) {
				origCodeIndices = append(origCodeIndices, idx)
			}
		}
	} else {
		for idx, sec := range img.Sections {
			if vmpSet[idx] {
				continue
			}
			if isOrigCodeSection(sec) {
				origCodeIndices = append(origCodeIndices, idx)
			}
		}
	}
	if len(origCodeIndices) == 0 {
		return nil, 0, nil
	}

	// Collect all E8 rel32 (and legacy E9 rel32) candidates targeting a VMP section.
	var candidates []thunkCandidate
	for _, idx := range origCodeIndices {
		sec := img.Sections[idx]
		start := sec.VirtualAddress
		end := sectionRVAEnd(sec, memLen)
		if end <= start+5 {
			continue
		}
		code := imgMem[start:end]
		limit := len(code) - 5
		for i := 0; i <= limit; i++ {
			op := code[i]
			if op != 0xE8 && op != 0xE9 {
				continue
			}
			rel := int32(binary.LittleEndian.Uint32(code[i+1 : i+5]))
			opRVA := start + uint32(i)
			target := uint32(int64(opRVA) + 5 + int64(rel))
			if !inRanges(target, vmpRanges) {
				continue
			}
			candidates = append(candidates, thunkCandidate{
				opRVA:    opRVA,
				thunkRVA: target,
				opcode:   op,
				secStart: start,
				secEnd:   end,
			})
		}
	}

	if len(candidates) == 0 {
		return nil, 0, nil
	}

	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if workers < 1 {
		workers = 1
	}
	if workers > len(candidates) {
		workers = len(candidates)
	}

	// Shared read-only context across all workers (zero copy of PE image).
	shared := &thunkScanContext{
		img:       img,
		env:       env,
		imgMem:    imgMem,
		imgBase:   img.ImageBase,
		imgEnd:    img.ImageBase + uint64(memLen),
		is64:      img.Is64,
		ptrSize:   uint64(img.PtrSize()),
		vmpRanges: vmpRanges,
	}
	if shared.ptrSize == 0 {
		if shared.is64 {
			shared.ptrSize = 8
		} else {
			shared.ptrSize = 4
		}
	}

	type workerResult struct {
		sites      []ResolvedSite
		unresolved int
	}

	results := make([]workerResult, workers)
	var wg sync.WaitGroup
	chunk := (len(candidates) + workers - 1) / workers

	for w := 0; w < workers; w++ {
		lo := w * chunk
		if lo >= len(candidates) {
			break
		}
		hi := lo + chunk
		if hi > len(candidates) {
			hi = len(candidates)
		}
		wg.Add(1)
		go func(workerID int, slice []thunkCandidate) {
			defer wg.Done()
			runner := newThunkWorker(shared)
			var localSites []ResolvedSite
			localUnresolved := 0
			for _, cand := range slice {
				site, ok, looksLikeUnresolved := runner.probeCandidate(cand)
				if ok {
					localSites = append(localSites, site)
				} else if looksLikeUnresolved {
					localUnresolved++
				}
			}
			results[workerID] = workerResult{
				sites:      localSites,
				unresolved: localUnresolved,
			}
		}(w, candidates[lo:hi])
	}
	wg.Wait()

	// Merge worker results.
	totalSites := 0
	totalUnresolved := 0
	for _, r := range results {
		totalSites += len(r.sites)
		totalUnresolved += r.unresolved
	}
	if totalSites == 0 {
		return nil, totalUnresolved, nil
	}

	merged := make([]ResolvedSite, 0, totalSites)
	for _, r := range results {
		merged = append(merged, r.sites...)
	}

	// Sort deterministically and deduplicate overlapping intervals.
	deduped := deduplicateSites(merged)
	return deduped, totalUnresolved, nil
}

// thunkScanContext holds immutable shared state read by all thunk worker goroutines.
type thunkScanContext struct {
	img       *pe.Image
	env       *x86.WinEnv
	imgMem    []byte
	imgBase   uint64
	imgEnd    uint64
	is64      bool
	ptrSize   uint64
	vmpRanges []addrRange
}

// thunkWorker owns a lightweight reusable x86.CPU and an isolated 4KB stack buffer.
// ImgMem is shared read-only (non-stack writes abort immediately).
type thunkWorker struct {
	ctx       *thunkScanContext
	cpu       x86.CPU
	stackBuf  [thunkStackSize]byte
	stackBase uint64
	sp0       uint64
	initRegs  [16]uint64
	sent0     uint64
	sent1     uint64
	sent2     uint64

	// Per-run transient flags (reset before each run).
	abortedWrite bool
	extTarget    uint64
	hitExternal  bool
	returnedCode bool
	retPC        uint64
	startVA      uint64
	origSecLoVA  uint64
	origSecHiVA  uint64
	allowSecVA   uint64 // second instruction VA allowed when running with 1-byte prefix
}

func newThunkWorker(ctx *thunkScanContext) *thunkWorker {
	w := &thunkWorker{
		ctx: ctx,
	}
	if ctx.is64 {
		w.stackBase = thunkStackBase64
		w.sent0 = stackSentinel0_64
		w.sent1 = stackSentinel1_64
		w.sent2 = stackSentinel2_64
	} else {
		w.stackBase = thunkStackBase32
		w.sent0 = stackSentinel0_32
		w.sent1 = stackSentinel1_32
		w.sent2 = stackSentinel2_32
	}
	w.sp0 = w.stackBase + thunkStackInitOff

	// Distinct non-zero sentinel values per GPR (guaranteed never to match a synthetic stub VA).
	for r := 0; r < 16; r++ {
		if ctx.is64 {
			w.initRegs[r] = 0x1010101010101010*uint64(r+1) + 0x0102030405060708
		} else {
			w.initRegs[r] = uint64(uint32(0x10101010*uint32(r+1) + 0x01020304))
		}
	}
	w.initRegs[x86.RSP] = w.sp0

	// Configure lightweight CPU sharing ImgMem strictly read-only (ImgRO=true prevents any
	// concurrent write races on shared ImgMem), with isolated 4KB stack and NO shared Cache
	// (avoiding concurrent mutation of DecodeCache across goroutines).
	w.cpu.Is64 = ctx.is64
	w.cpu.ImgBase = ctx.imgBase
	w.cpu.ImgMem = ctx.imgMem
	w.cpu.ImgRO = true
	w.cpu.StackBase = w.stackBase
	w.cpu.StackMem = w.stackBuf[:]

	// Guard against writes outside the worker's private stack (any non-stack write aborts cleanly).
	stackLo := w.stackBase
	stackHi := w.stackBase + thunkStackSize

	w.cpu.OnMemWrite = func(cpu *x86.CPU, addr uint64, size uint8, val uint64) {
		if addr < stackLo || addr+uint64(size) > stackHi {
			w.abortedWrite = true
		}
	}
	w.cpu.OnExternal = func(cpu *x86.CPU, target uint64) bool {
		w.hitExternal = true
		w.extTarget = target
		cpu.RIP = target
		return true
	}

	return w
}

// resetState initializes registers, flags, and stack sentinels for one micro-emulation run.
func (w *thunkWorker) resetState(startVA, allowSecVA, origSecLoVA, origSecHiVA uint64) {
	w.cpu.Regs = w.initRegs
	w.cpu.RIP = startVA
	w.cpu.Flags = 0x202
	w.cpu.Steps = 0

	w.abortedWrite = false
	w.hitExternal = false
	w.extTarget = 0
	w.returnedCode = false
	w.retPC = 0
	w.startVA = startVA
	w.allowSecVA = allowSecVA
	w.origSecLoVA = origSecLoVA
	w.origSecHiVA = origSecHiVA

	// Clear only the active window of the 4KB stack around sp0 to keep reset fast.
	clear(w.stackBuf[thunkStackInitOff-0x200 : thunkStackInitOff+0x100])

	// Write distinct stack sentinels at [sp0], [sp0+W], [sp0+2W].
	w.writeStackWord(thunkStackInitOff, w.sent0)
	w.writeStackWord(thunkStackInitOff+int(w.ctx.ptrSize), w.sent1)
	w.writeStackWord(thunkStackInitOff+2*int(w.ctx.ptrSize), w.sent2)
}

func (w *thunkWorker) writeStackWord(off int, val uint64) {
	if off < 0 || off+int(w.ctx.ptrSize) > thunkStackSize {
		return
	}
	if w.ctx.is64 {
		binary.LittleEndian.PutUint64(w.stackBuf[off:off+8], val)
	} else {
		binary.LittleEndian.PutUint32(w.stackBuf[off:off+4], uint32(val))
	}
}

func (w *thunkWorker) readStackWordVA(va uint64) (uint64, bool) {
	if va < w.stackBase || va+w.ctx.ptrSize > w.stackBase+thunkStackSize {
		return 0, false
	}
	off := int(va - w.stackBase)
	if w.ctx.is64 {
		return binary.LittleEndian.Uint64(w.stackBuf[off : off+8]), true
	}
	return uint64(binary.LittleEndian.Uint32(w.stackBuf[off : off+4])), true
}

func (w *thunkWorker) curSP() uint64 {
	if w.ctx.is64 {
		return w.cpu.Regs[x86.RSP]
	}
	return uint64(uint32(w.cpu.Regs[x86.RSP]))
}

func (w *thunkWorker) regVal(r int) uint64 {
	if w.ctx.is64 {
		return w.cpu.Regs[r]
	}
	return uint64(uint32(w.cpu.Regs[r]))
}

// runFrom executes up to thunkMaxSteps starting at startVA until it hits an external target,
// returns to original code, aborts on a non-stack write, or exceeds thunkMaxSteps.
func (w *thunkWorker) runFrom(startVA, allowSecVA, origSecLoVA, origSecHiVA uint64) (steps uint64, err error) {
	w.resetState(startVA, allowSecVA, origSecLoVA, origSecHiVA)
	textGadgetHops := 0
	isOrigStop := func(addr uint64) bool {
		if addr < origSecLoVA || addr >= origSecHiVA || addr == startVA || addr == allowSecVA {
			return false
		}
		// Returning right after the call site (SiteMov) always stops immediately.
		if addr >= allowSecVA+5 && addr <= allowSecVA+8 {
			return true
		}
		// VMP 3.12 import thunks occasionally bounce through a `ret`/`jmp` ROP gadget
		// located elsewhere in .text before transferring to the target API stub.
		if textGadgetHops < 8 {
			rva := addr - w.ctx.imgBase
			if rva < uint64(len(w.ctx.imgMem)) {
				b := w.ctx.imgMem[rva]
				if b == 0xC3 || b == 0xC2 || b == 0xE9 || b == 0xEB {
					textGadgetHops++
					return false
				}
			}
		}
		return true
	}
	for steps = 0; steps < thunkMaxSteps; steps++ {
		pc := w.cpu.RIP
		if !w.ctx.is64 {
			pc = uint64(uint32(pc))
		}
		if pc < w.ctx.imgBase || pc >= w.ctx.imgEnd {
			w.hitExternal = true
			w.extTarget = pc
			return steps, nil
		}
		if isOrigStop(pc) {
			w.returnedCode = true
			w.retPC = pc
			return steps, nil
		}
		_, err = w.cpu.Step()
		if w.abortedWrite {
			return steps + 1, err
		}
		if w.hitExternal {
			return steps + 1, nil
		}
		if err != nil {
			// Check if RIP already reached an external stub or original code before the error.
			nextPC := w.cpu.RIP
			if !w.ctx.is64 {
				nextPC = uint64(uint32(nextPC))
			}
			if nextPC < w.ctx.imgBase || nextPC >= w.ctx.imgEnd {
				w.hitExternal = true
				w.extTarget = nextPC
				return steps + 1, nil
			}
			return steps + 1, err
		}
		nextPC := w.cpu.RIP
		if !w.ctx.is64 {
			nextPC = uint64(uint32(nextPC))
		}
		if nextPC < w.ctx.imgBase || nextPC >= w.ctx.imgEnd {
			w.hitExternal = true
			w.extTarget = nextPC
			return steps + 1, nil
		}
		if isOrigStop(nextPC) {
			w.returnedCode = true
			w.retPC = nextPC
			return steps + 1, nil
		}
	}
	return thunkMaxSteps, nil
}

// probeCandidate micro-emulates a single E8/E9 -> VMP candidate starting at opRVA,
// classifies it as SiteCall / SiteJmp / SiteMov, deduces exact SiteRVA & SiteLen,
// and double-checks by re-emulating from the deduced SiteRVA when a prefix byte is present.
func (w *thunkWorker) probeCandidate(cand thunkCandidate) (ResolvedSite, bool, bool) {
	imgBase := w.ctx.imgBase
	ptrSize := int64(w.ctx.ptrSize)
	origLoVA := imgBase + uint64(cand.secStart)
	origHiVA := imgBase + uint64(cand.secEnd)
	opVA := imgBase + uint64(cand.opRVA)

	steps, _ := w.runFrom(opVA, opVA, origLoVA, origHiVA)
	if w.abortedWrite || steps >= thunkMaxSteps {
		return ResolvedSite{}, false, false
	}

	spFinal := w.curSP()
	spDelta := int64(spFinal) - int64(w.sp0)

	// -------------------------------------------------------------------------
	// Case 1: Execution transferred to an external synthetic API stub VA.
	// -------------------------------------------------------------------------
	if w.hitExternal {
		api, found := w.ctx.env.LookupStub(w.extTarget)
		if !found {
			// Could be a bogus/unmapped jump from a false-positive E8 byte, or an unresolved stub.
			return ResolvedSite{}, false, false
		}

		topWord, topOK := w.readStackWordVA(spFinal)
		if !topOK {
			return ResolvedSite{}, false, false
		}

		// Handle legacy 5-byte E9 JMP rel32 -> thunk -> API.
		if cand.opcode == 0xE9 {
			if spDelta == 0 && topWord == w.sent0 && w.regsPreservedExcept(-1) {
				return ResolvedSite{
					SiteRVA:  cand.opRVA,
					SiteLen:  5,
					Kind:     SiteJmp,
					ThunkRVA: cand.thunkRVA,
					API:      api,
				}, true, false
			}
			// Check for 6-byte prefix push + E9 (rare)
			if spDelta == ptrSize && topWord == w.sent1 && cand.opRVA > cand.secStart {
				if site, ok := w.verifyFromSiteStart(cand, cand.opRVA-1, 6, SiteJmp, 0, api); ok {
					return site, true, false
				}
			}
			return ResolvedSite{}, false, false
		}

		// E8 rel32 transferred to API stub: classify CALL vs JMP and prefix vs suffix junk!
		// Subcase 1a: `E8 rel32 <1B junk>` (6B CALL)
		//   spFinal == sp0 - W, [spFinal] == opVA + 6
		if spDelta == -ptrSize && topWord == opVA+6 {
			if w.regsPreservedExcept(-1) {
				return ResolvedSite{
					SiteRVA:  cand.opRVA,
					SiteLen:  6,
					Kind:     SiteCall,
					ThunkRVA: cand.thunkRVA,
					API:      api,
				}, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 1a-legacy: `E8 rel32` (5B CALL, legacy VMP 2.x/3.x without junk)
		//   spFinal == sp0 - W, [spFinal] == opVA + 5
		if spDelta == -ptrSize && topWord == opVA+5 {
			if w.regsPreservedExcept(-1) {
				return ResolvedSite{
					SiteRVA:  cand.opRVA,
					SiteLen:  5,
					Kind:     SiteCall,
					ThunkRVA: cand.thunkRVA,
					API:      api,
				}, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 1a-ext: `E8 rel32 <2B junk>` (7B CALL, defensive)
		if spDelta == -ptrSize && topWord == opVA+7 {
			if w.regsPreservedExcept(-1) {
				return ResolvedSite{
					SiteRVA:  cand.opRVA,
					SiteLen:  7,
					Kind:     SiteCall,
					ThunkRVA: cand.thunkRVA,
					API:      api,
				}, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 1b: `<1B push reg> E8 rel32` (6B CALL)
		//   Starting at E8, thunk popped saved reg at sp0 and wrote opVA+5 to [sp0]:
		//   spFinal == sp0, [spFinal] == opVA + 5 -> siteStart = opRVA - 1, siteLen = 6.
		if spDelta == 0 && topWord == opVA+5 && cand.opRVA > cand.secStart {
			if site, ok := w.verifyFromSiteStart(cand, cand.opRVA-1, 6, SiteCall, 0, api); ok {
				return site, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 1b-2: `<1B prefix> E8 rel32 <1B junk>` (7B CALL, defensive)
		if spDelta == 0 && topWord == opVA+6 && cand.opRVA > cand.secStart {
			if site, ok := w.verifyFromSiteStart(cand, cand.opRVA-1, 7, SiteCall, 0, api); ok {
				return site, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 1c: `<1B pop reg> E8 rel32` (6B CALL — defensive if VMP emits pop prefix)
		//   Starting at E8, thunk pushed extra slot to undo pop -> spFinal == sp0 - 2*W, [spFinal] == opVA + 5.
		if spDelta == -2*ptrSize && topWord == opVA+5 && cand.opRVA > cand.secStart {
			if site, ok := w.verifyFromSiteStart(cand, cand.opRVA-1, 6, SiteCall, 0, api); ok {
				return site, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 2a: `E8 rel32 <1B junk>` (6B JMP)
		//   Thunk discarded call's return addr -> spFinal == sp0, [spFinal] == sent0.
		if spDelta == 0 && topWord == w.sent0 {
			if w.regsPreservedExcept(-1) {
				siteLen := uint8(6)
				// In 6B JMP `E8 rel32 <1B junk>`, the trailing byte is unreachable junk,
				// EXCEPT if there are fewer than 6 bytes left in the section (then 5B legacy JMP).
				if cand.opRVA+6 > cand.secEnd {
					siteLen = 5
				}
				return ResolvedSite{
					SiteRVA:  cand.opRVA,
					SiteLen:  siteLen,
					Kind:     SiteJmp,
					ThunkRVA: cand.thunkRVA,
					API:      api,
				}, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 2b: `<1B push reg> E8 rel32` (6B JMP)
		//   Starting at E8, thunk popped saved reg at sp0 AND call's return addr ->
		//   spFinal == sp0 + W, [spFinal] == sent1 -> siteStart = opRVA - 1, siteLen = 6.
		if spDelta == ptrSize && topWord == w.sent1 && cand.opRVA > cand.secStart {
			if site, ok := w.verifyFromSiteStart(cand, cand.opRVA-1, 6, SiteJmp, 0, api); ok {
				return site, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Subcase 2c: `<1B pop reg> E8 rel32` (6B JMP — defensive)
		if spDelta == -ptrSize && topWord == w.sent0 && cand.opRVA > cand.secStart {
			if site, ok := w.verifyFromSiteStart(cand, cand.opRVA-1, 6, SiteJmp, 0, api); ok {
				return site, true, false
			}
			return ResolvedSite{}, false, false
		}

		return ResolvedSite{}, false, false
	}

	// -------------------------------------------------------------------------
	// Case 2: Execution returned into the originating executable section
	//         -> check for `MOV reg, [IAT]` thunk!
	// -------------------------------------------------------------------------
	if w.returnedCode && cand.opcode == 0xE8 {
		if w.retPC < opVA+5 || w.retPC > opVA+8 {
			return ResolvedSite{}, false, false
		}
		retRVA := uint32(w.retPC - imgBase)

		// Find unique GPR holding a synthetic API stub VA.
		dstReg, api, ok := w.findUniqueStubReg()
		if !ok {
			return ResolvedSite{}, false, false
		}

		// Case 2a: No 1-byte prefix before E8 (e.g. `E8 rel32 <2B junk>` on x64, `E8 rel32 <1B junk>` or `E8 rel32` on x86).
		if spDelta == 0 {
			siteLen := retRVA - cand.opRVA
			if siteLen >= 5 && siteLen <= 7 && w.regsPreservedExcept(int(dstReg)) {
				return ResolvedSite{
					SiteRVA:  cand.opRVA,
					SiteLen:  uint8(siteLen),
					Kind:     SiteMov,
					DstReg:   dstReg,
					ThunkRVA: cand.thunkRVA,
					API:      api,
				}, true, false
			}
			return ResolvedSite{}, false, false
		}

		// Case 2b: 1-byte prefix before E8 (push reg 50..57 gives spDelta == +W;
		// pop reg 58..5F gives spDelta == -W because thunk pushed to undo pop!).
		if (spDelta == ptrSize || spDelta == -ptrSize) && cand.opRVA > cand.secStart {
			siteStart := cand.opRVA - 1
			siteLen := retRVA - siteStart
			if siteLen >= 5 && siteLen <= 7 {
				if site, verified := w.verifyFromSiteStart(cand, siteStart, uint8(siteLen), SiteMov, dstReg, api); verified {
					return site, true, false
				}
			}
		}

		// Case 2c: 2-byte prefix before E8 (e.g., REX + push/pop `41 50..5F` on x64 -> 7B total: `41 50 E8 rel32`).
		if w.ctx.is64 && (spDelta == ptrSize || spDelta == -ptrSize) && cand.opRVA >= cand.secStart+2 {
			prefix0 := w.ctx.imgMem[cand.opRVA-2]
			prefix1 := w.ctx.imgMem[cand.opRVA-1]
			if (prefix0&0xF0) == 0x40 && (prefix1 >= 0x50 && prefix1 <= 0x5F) {
				siteStart := cand.opRVA - 2
				siteLen := retRVA - siteStart
				if siteLen >= 6 && siteLen <= 7 {
					if site, verified := w.verifyFromSiteStart(cand, siteStart, uint8(siteLen), SiteMov, dstReg, api); verified {
						return site, true, false
					}
				}
			}
		}
	}

	return ResolvedSite{}, false, false
}

// verifyFromSiteStart re-emulates starting at the deduced siteStart (including the
// preceding push/pop prefix instruction) and enforces exact stack balance and full
// GPR preservation invariants to guarantee zero false positives.
func (w *thunkWorker) verifyFromSiteStart(
	cand thunkCandidate,
	siteStart uint32,
	siteLen uint8,
	expectedKind SiteKind,
	expectedDstReg uint8,
	expectedAPI x86.ResolvedAPI,
) (ResolvedSite, bool) {
	imgBase := w.ctx.imgBase
	ptrSize := int64(w.ctx.ptrSize)
	origLoVA := imgBase + uint64(cand.secStart)
	origHiVA := imgBase + uint64(cand.secEnd)
	startVA := imgBase + uint64(siteStart)
	opVA := imgBase + uint64(cand.opRVA)

	// Allow executing the prefix instruction at startVA AND the E8/E9 at opVA.
	steps, _ := w.runFrom(startVA, opVA, origLoVA, origHiVA)
	if w.abortedWrite || steps >= thunkMaxSteps {
		return ResolvedSite{}, false
	}

	spFinal := w.curSP()
	spDelta := int64(spFinal) - int64(w.sp0)

	switch expectedKind {
	case SiteCall:
		if !w.hitExternal {
			return ResolvedSite{}, false
		}
		api, found := w.ctx.env.LookupStub(w.extTarget)
		if !found || api.StubVA != expectedAPI.StubVA {
			return ResolvedSite{}, false
		}
		topWord, topOK := w.readStackWordVA(spFinal)
		if !topOK {
			return ResolvedSite{}, false
		}
		expectedRetVA := imgBase + uint64(siteStart) + uint64(siteLen)
		if spDelta != -ptrSize || topWord != expectedRetVA {
			return ResolvedSite{}, false
		}
		if !w.regsPreservedExcept(-1) {
			return ResolvedSite{}, false
		}
		return ResolvedSite{
			SiteRVA:  siteStart,
			SiteLen:  siteLen,
			Kind:     SiteCall,
			ThunkRVA: cand.thunkRVA,
			API:      api,
		}, true

	case SiteJmp:
		if !w.hitExternal {
			return ResolvedSite{}, false
		}
		api, found := w.ctx.env.LookupStub(w.extTarget)
		if !found || api.StubVA != expectedAPI.StubVA {
			return ResolvedSite{}, false
		}
		topWord, topOK := w.readStackWordVA(spFinal)
		if !topOK {
			return ResolvedSite{}, false
		}
		if spDelta != 0 || topWord != w.sent0 {
			return ResolvedSite{}, false
		}
		if !w.regsPreservedExcept(-1) {
			return ResolvedSite{}, false
		}
		return ResolvedSite{
			SiteRVA:  siteStart,
			SiteLen:  siteLen,
			Kind:     SiteJmp,
			ThunkRVA: cand.thunkRVA,
			API:      api,
		}, true

	case SiteMov:
		if !w.returnedCode {
			return ResolvedSite{}, false
		}
		expectedRetVA := imgBase + uint64(siteStart) + uint64(siteLen)
		if w.retPC != expectedRetVA {
			return ResolvedSite{}, false
		}
		if spDelta != 0 {
			return ResolvedSite{}, false
		}
		topWord, topOK := w.readStackWordVA(spFinal)
		if !topOK || topWord != w.sent0 {
			return ResolvedSite{}, false
		}
		dstReg, api, found := w.findUniqueStubReg()
		if !found || dstReg != expectedDstReg || api.StubVA != expectedAPI.StubVA {
			return ResolvedSite{}, false
		}
		if !w.regsPreservedExcept(int(dstReg)) {
			return ResolvedSite{}, false
		}
		return ResolvedSite{
			SiteRVA:  siteStart,
			SiteLen:  siteLen,
			Kind:     SiteMov,
			DstReg:   dstReg,
			ThunkRVA: cand.thunkRVA,
			API:      api,
		}, true
	}

	return ResolvedSite{}, false
}

// findUniqueStubReg inspects all GPRs (except RSP) and succeeds iff EXACTLY ONE
// GPR holds a synthetic API stub VA known to env.LookupStub.
func (w *thunkWorker) findUniqueStubReg() (uint8, x86.ResolvedAPI, bool) {
	numRegs := 8
	if w.ctx.is64 {
		numRegs = 16
	}
	foundCount := 0
	var dstReg uint8
	var foundAPI x86.ResolvedAPI
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP {
			continue
		}
		v := w.regVal(r)
		if v == w.initRegs[r] {
			continue
		}
		if api, ok := w.ctx.env.LookupStub(v); ok {
			foundCount++
			if foundCount > 1 {
				return 0, x86.ResolvedAPI{}, false
			}
			dstReg = uint8(r)
			foundAPI = api
		}
	}
	if foundCount != 1 {
		return 0, x86.ResolvedAPI{}, false
	}
	return dstReg, foundAPI, true
}

// regsPreservedExcept checks that every GPR (other than RSP and skipReg) still equals
// its initial canary value.
func (w *thunkWorker) regsPreservedExcept(skipReg int) bool {
	numRegs := 8
	if w.ctx.is64 {
		numRegs = 16
	}
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP || r == skipReg {
			continue
		}
		if w.regVal(r) != w.initRegs[r] {
			return false
		}
	}
	return true
}

// deduplicateSites sorts resolved sites by SiteRVA and removes overlapping false-positive
// matches (e.g., an 0xE8 byte embedded inside another resolved site's displacement or junk).
// When two sites overlap, prefer the longer / earlier verified site (and prefer CALL/MOV over JMP
// if identical start RVA).
func deduplicateSites(sites []ResolvedSite) []ResolvedSite {
	if len(sites) <= 1 {
		return sites
	}
	sort.Slice(sites, func(i, j int) bool {
		if sites[i].SiteRVA != sites[j].SiteRVA {
			return sites[i].SiteRVA < sites[j].SiteRVA
		}
		if sites[i].SiteLen != sites[j].SiteLen {
			return sites[i].SiteLen > sites[j].SiteLen
		}
		return sites[i].Kind < sites[j].Kind
	})

	out := make([]ResolvedSite, 0, len(sites))
	var lastEnd uint32
	for _, s := range sites {
		if len(out) > 0 && s.SiteRVA < lastEnd {
			// Overlaps the previously accepted interval [prev.SiteRVA, lastEnd).
			continue
		}
		out = append(out, s)
		lastEnd = s.SiteRVA + uint32(s.SiteLen)
	}
	return out
}
