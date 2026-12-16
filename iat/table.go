package iat

import (
	"encoding/binary"
	"fmt"
	"sort"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const defaultResolveMaxSteps uint64 = 3_000_000_000

// ResolveImportTable ensures the VMP EP loader has run (reusing env when already
// populated by unpack.Unpack, or creating and running a fresh x86.WinEnv when nil),
// syncs unpacked original sections into img.Mem, classifies Case A vs Case B,
// extracts all plaintext DirectSlots in original sections, records populated
// VMPSlots inside VMP sections for diagnostics, and recovers the OEP.
func ResolveImportTable(img *pe.Image, env *x86.WinEnv, vmpInfo pe.VMPSectionInfo, maxSteps uint64) (*TableResult, error) {
	if img == nil {
		return nil, fmt.Errorf("iat: nil PE image")
	}
	if len(vmpInfo.VMPIndices) == 0 && len(vmpInfo.OrigIndices) == 0 {
		vmpInfo = img.ClassifyVMP()
	}

	res := &TableResult{
		WinEnv:   env,
		VMPSlots: make(map[uint32]x86.ResolvedAPI),
		OEP:      img.EntryPoint,
	}

	vmpIdxSet := make(map[int]bool, len(vmpInfo.VMPIndices))
	for _, idx := range vmpInfo.VMPIndices {
		vmpIdxSet[idx] = true
	}

	epSecIdx := img.SectionOfRVA(img.EntryPoint)
	epInVMP := epSecIdx >= 0 && vmpIdxSet[epSecIdx]

	// Determine whether we need to run a fresh WinEnv to execute VMP's EP loader.
	// - If env != nil (reused from unpack.Result.WinEnv), use it immediately with zero extra EP emulation.
	// - If env == nil and EP is inside a VMP section (e.g. unpacked ImportProtection-only samples
	//   like 11_iat_only_nasm_x64 / 12_iat_only_nasm_x86, or direct iat.Fix without prior unpack),
	//   create WinEnv and run EP loader to OEP so all encrypted .vmp0 slots and direct IAT pointers are populated.
	// - If env == nil and EP is NOT inside a VMP section (e.g. virt-only samples 15/16 or legacy
	//   static unpack with intact Import Dir), fall back cleanly without running EP.
	if env == nil && epInVMP {
		if maxSteps == 0 {
			maxSteps = defaultResolveMaxSteps
		}
		env = x86.NewWinEnv(img)
		if err := env.RunToOEP(maxSteps); err != nil {
			// Even if RunToOEP hit step limit or stopped early, partial slots may still be populated;
			// surface error only if we neither reached OEP nor recorded any slots/stubs.
			if !env.ReachedOEP && len(env.WrittenSlots) == 0 {
				return nil, fmt.Errorf("iat: WinEnv.RunToOEP failed: %w", err)
			}
		}
		res.WinEnv = env
	}

	// Sync unpacked original section memory from env.CPU.ImgMem into img.Mem if needed.
	if env != nil && env.CPU != nil && len(env.CPU.ImgMem) > 0 {
		syncOriginalMemory(img, env, vmpInfo, vmpIdxSet)
		if env.ReachedOEP && env.OEP != 0 {
			res.OEP = env.OEP
		}
	}

	// Legacy / static fallback when no WinEnv ran (e.g. legacy VMP 2.x/3.9 static unpack
	// or virt-only binary with original Import Directory preserved intact).
	if env == nil {
		return resolveStaticFallback(img, vmpInfo, vmpIdxSet, res)
	}

	// Scan original (non-VMP) sections and env.WrittenSlots for plaintext resolved API pointers,
	// and scan VMP sections for populated plaintext/stub slots (diagnostic).
	res.DirectSlots, res.VMPSlots = scanResolvedSlots(img, env, vmpInfo, vmpIdxSet)

	// Classify Case A (Packed without ImportProtection) vs Case B (ImportProtection enabled).
	res.IsCaseA, res.IsCaseB = classifyImportMode(img, env, vmpInfo, vmpIdxSet, res.DirectSlots)

	return res, nil
}

// syncOriginalMemory copies unpacked/populated image pages from env.CPU.ImgMem into img.Mem
// if they do not already alias the same backing array.
// Original sections get updated with unpacked code/data/IAT pointers; VMP sections are also
// synced so downstream thunk micro-emulation and diagnostic scans see populated VMP slots.
func syncOriginalMemory(img *pe.Image, env *x86.WinEnv, vmpInfo pe.VMPSectionInfo, vmpIdxSet map[int]bool) {
	src := env.CPU.ImgMem
	if len(src) == 0 || len(img.Mem) == 0 {
		return
	}
	// Fast check: if img.Mem and env.CPU.ImgMem already share the exact same backing memory, no copy needed.
	if &img.Mem[0] == &src[0] && len(img.Mem) == len(src) {
		return
	}

	// Copy every original (non-VMP) section whose virtual span fits inside both slices.
	for i := range img.Sections {
		if vmpIdxSet[i] {
			continue
		}
		sec := img.Sections[i]
		rva := sec.VirtualAddress
		size := sectionMappedSize(img, sec)
		if size == 0 {
			continue
		}
		copySpan(img.Mem, src, rva, size)
	}

	// Also sync populated VMP code/data sections (e.g. .vmp0 where encrypted IAT slots live)
	// so img.Mem stays consistent with env.CPU.ImgMem if anything inspects img.Mem directly.
	for _, idx := range vmpInfo.VMPIndices {
		if idx < 0 || idx >= len(img.Sections) {
			continue
		}
		sec := img.Sections[idx]
		size := sectionMappedSize(img, sec)
		if size == 0 {
			continue
		}
		copySpan(img.Mem, src, sec.VirtualAddress, size)
	}
}

func sectionMappedSize(img *pe.Image, sec pe.Section) uint32 {
	size := sec.VirtualSize
	if sec.SizeOfRawData > size {
		size = sec.SizeOfRawData
	}
	if size == 0 {
		return 0
	}
	if img.SectionAlign > 0 {
		size = img.AlignUp(size, img.SectionAlign)
	}
	return size
}

func copySpan(dst, src []byte, rva, size uint32) {
	start := uint64(rva)
	end := start + uint64(size)
	if start >= uint64(len(dst)) || start >= uint64(len(src)) {
		return
	}
	if end > uint64(len(dst)) {
		end = uint64(len(dst))
	}
	if end > uint64(len(src)) {
		end = uint64(len(src))
	}
	if end > start {
		copy(dst[start:end], src[start:end])
	}
}

// scanResolvedSlots scans all original (non-VMP) sections (aligned to PtrSize) plus
// env.WrittenSlots for plaintext resolved API stub addresses matching env.LookupStub.
// It returns sorted DirectSlots (for original sections) and a diagnostic map of
// populated plaintext slots inside VMP sections.
func scanResolvedSlots(
	img *pe.Image,
	env *x86.WinEnv,
	vmpInfo pe.VMPSectionInfo,
	vmpIdxSet map[int]bool,
) ([]DirectSlot, map[uint32]x86.ResolvedAPI) {
	mem := img.Mem
	if env.CPU != nil && len(env.CPU.ImgMem) > 0 {
		mem = env.CPU.ImgMem
	}

	ptrSize := uint32(img.PtrSize())
	if ptrSize != 4 && ptrSize != 8 {
		if img.Is64 {
			ptrSize = 8
		} else {
			ptrSize = 4
		}
	}

	directMap := make(map[uint32]x86.ResolvedAPI)
	vmpSlots := make(map[uint32]x86.ResolvedAPI)

	// Helper to read a pointer-sized value from flat image memory.
	readPtr := func(rva uint32) (uint64, bool) {
		end := uint64(rva) + uint64(ptrSize)
		if end > uint64(len(mem)) {
			return 0, false
		}
		if ptrSize == 8 {
			return binary.LittleEndian.Uint64(mem[rva : rva+8]), true
		}
		return uint64(binary.LittleEndian.Uint32(mem[rva : rva+4])), true
	}

	// 1. Scan all original (non-VMP) sections aligned to PtrSize.
	// Note: In VMP 3.12 Case A, IAT_COPY_INFO copies resolved pointers from .vmp1
	// straight into original IAT slots (.idata/.rdata/.data). In Case B (Go/Rust/Delphi),
	// IMPORT_INFO writes plaintext API pointers (delta_key == 0) into .data/.rdata/.idata.
	for i, sec := range img.Sections {
		if vmpIdxSet[i] {
			continue
		}
		// Skip .reloc / .rsrc / debug sections that never hold live IAT pointers,
		// while scanning all code/data/rdata/idata/bss/custom sections.
		if isNonIATMetadataSection(sec.Name) {
			continue
		}
		size := sectionScanSize(img, sec)
		if size < ptrSize {
			continue
		}
		start := sec.VirtualAddress
		limit := uint64(start) + uint64(size)
		if limit > uint64(len(mem)) {
			limit = uint64(len(mem))
		}
		// Align start up to ptrSize boundary just in case.
		for rva := uint64(start); rva+uint64(ptrSize) <= limit; rva += uint64(ptrSize) {
			val, ok := readPtr(uint32(rva))
			if !ok || val == 0 {
				continue
			}
			if api, found := env.LookupStub(val); found {
				directMap[uint32(rva)] = api
			}
		}
	}

	// Also inspect every RVA recorded in env.WrittenSlots (catches unaligned or
	// explicitly tracked slots in original sections, and records VMP section slots!).
	for rva, val := range env.WrittenSlots {
		secIdx := img.SectionOfRVA(rva)
		if secIdx < 0 {
			continue
		}
		// Prefer the final memory value at rva (in case slot was overwritten later),
		// falling back to the logged written value.
		curVal, ok := readPtr(rva)
		var api x86.ResolvedAPI
		var found bool
		if ok && curVal != 0 {
			api, found = env.LookupStub(curVal)
		}
		if !found && val != 0 {
			api, found = env.LookupStub(val)
		}
		if !found {
			continue
		}
		if vmpIdxSet[secIdx] {
			vmpSlots[rva] = api
		} else if !isNonIATMetadataSection(img.Sections[secIdx].Name) {
			directMap[rva] = api
		}
	}

	// 3. Diagnostic scan of VMP sections for any plaintext resolved stub pointers
	// (e.g. .vmp1 outer IAT populated by WinEnv or unencrypted VMP slots).
	for _, idx := range vmpInfo.VMPIndices {
		if idx < 0 || idx >= len(img.Sections) {
			continue
		}
		sec := img.Sections[idx]
		scanVMPSectionSlots(img, env, mem, sec, ptrSize, vmpSlots)
	}

	// Sort DirectSlots deterministically by ascending SlotRVA so contiguous original
	// IAT blocks remain in exact original order.
	slots := make([]DirectSlot, 0, len(directMap))
	for rva, api := range directMap {
		slots = append(slots, DirectSlot{
			SlotRVA: rva,
			API:     api,
		})
	}
	sort.Slice(slots, func(i, j int) bool {
		return slots[i].SlotRVA < slots[j].SlotRVA
	})

	return slots, vmpSlots
}

// scanVMPSectionSlots performs a fast diagnostic scan of a VMP section for plaintext
// stub pointers (using a quick address-range prefilter so multi-MB VMP sections scan
// in < 1 ms without hitting the map on random compressed/encrypted bytes).
func scanVMPSectionSlots(
	img *pe.Image,
	env *x86.WinEnv,
	mem []byte,
	sec pe.Section,
	ptrSize uint32,
	out map[uint32]x86.ResolvedAPI,
) {
	size := sectionScanSize(img, sec)
	if size < ptrSize {
		return
	}
	start := uint64(sec.VirtualAddress)
	limit := start + uint64(size)
	if limit > uint64(len(mem)) {
		limit = uint64(len(mem))
	}

	// Quick min/max bounds over synthetic stub addresses in env (if we have any).
	// Synthetic stubs typically live in high synthetic VA ranges (e.g. 0x7FF000000000+ on x64
	// or 0x70000000+ on x86) well outside the image; we filter out zero and in-image pointers
	// before calling env.LookupStub.
	imgStart := img.ImageBase
	imgEnd := img.ImageBase + uint64(len(mem))

	if ptrSize == 8 {
		for rva := start; rva+8 <= limit; rva += 8 {
			val := binary.LittleEndian.Uint64(mem[rva : rva+8])
			if val == 0 || (val >= imgStart && val < imgEnd) {
				continue
			}
			// Synthetic stub addresses are page/slot aligned (typically >= 0x10000); skip tiny ints.
			if val < 0x10000 {
				continue
			}
			if api, ok := env.LookupStub(val); ok {
				out[uint32(rva)] = api
			}
		}
	} else {
		for rva := start; rva+4 <= limit; rva += 4 {
			val := uint64(binary.LittleEndian.Uint32(mem[rva : rva+4]))
			if val == 0 || (val >= imgStart && val < imgEnd) {
				continue
			}
			if val < 0x10000 {
				continue
			}
			if api, ok := env.LookupStub(val); ok {
				out[uint32(rva)] = api
			}
		}
	}
}

func sectionScanSize(img *pe.Image, sec pe.Section) uint32 {
	size := sec.VirtualSize
	if sec.SizeOfRawData > size {
		size = sec.SizeOfRawData
	}
	if size == 0 {
		return 0
	}
	if img.SectionAlign > 0 {
		aligned := img.AlignUp(size, img.SectionAlign)
		if aligned > size {
			size = aligned
		}
	}
	// Clamp against the next section's VirtualAddress to avoid bleeding across sections.
	secEnd := uint64(sec.VirtualAddress) + uint64(size)
	for _, other := range img.Sections {
		if other.VirtualAddress > sec.VirtualAddress && uint64(other.VirtualAddress) < secEnd {
			secEnd = uint64(other.VirtualAddress)
		}
	}
	if secEnd <= uint64(sec.VirtualAddress) {
		return 0
	}
	return uint32(secEnd - uint64(sec.VirtualAddress))
}

// isNonIATMetadataSection skips resource, relocation, exception, and debug metadata
// sections that cannot contain live IAT slots.
func isNonIATMetadataSection(name string) bool {
	switch name {
	case ".rsrc", ".reloc", ".pdata", ".xdata", ".symtab":
		return true
	}
	if len(name) >= 7 && (name[:7] == ".zdebug" || name[:7] == ".debug_") {
		return true
	}
	return false
}

// classifyImportMode distinguishes Case A (packed without ImportProtection) from
// Case B (ImportProtection enabled, either standalone or combined with Pack).
//
// In Case A:
//   - Outer PE Import Directory (img.Imports) retains 100% of original DLLs and functions.
//   - VMP's IAT_COPY_INFO copies those exact resolved pointers into original non-VMP IAT slots,
//     so every (or nearly every) outer import appears in directSlots and no protected import
//     thunks exist in .text (or HasImportProt is false).
//
// In Case B:
//   - Outer PE Import Directory is stripped down to decoy imports (typically 1 per DLL, or
//     a few decoys for multi-descriptor DLLs such as Delphi), while code-section call sites
//     are redirected to encrypted thunks in VMP sections (and/or IMPORT_INFO resolves APIs
//     not present in outer img.Imports, such as Go's 45/46 direct .data slots).
func classifyImportMode(
	img *pe.Image,
	env *x86.WinEnv,
	vmpInfo pe.VMPSectionInfo,
	vmpIdxSet map[int]bool,
	directSlots []DirectSlot,
) (isCaseA bool, isCaseB bool) {
	// Quick structural checks on outer PE Import Directory vs recovered direct slots.
	outerKeys := make(map[string]bool, len(img.Imports))
	outerByDLL := make(map[string]int)
	for _, imp := range img.Imports {
		dllKey := normalizeDLL(imp.DLL)
		outerByDLL[dllKey]++
		outerKeys[tableAPIKey(imp.DLL, imp.Name, imp.Ordinal, imp.ByOrdinal)] = true
	}

	// Count how many DirectSlots match an API NOT present in outer img.Imports.
	// In Case B (e.g. Go with ImportProtection: 1 decoy in outer PE, 45/46 direct slots in .data),
	// almost all DirectSlots are absent from outer img.Imports!
	// In Case A (IAT_COPY_INFO), 100% of DirectSlots come directly from outer img.Imports!
	directNotInOuter := 0
	directInOuter := 0
	for _, ds := range directSlots {
		k := tableAPIKey(ds.API.DLL, ds.API.Name, ds.API.Ordinal, ds.API.ByOrdinal)
		if outerKeys[k] {
			directInOuter++
		} else {
			directNotInOuter++
		}
	}

	// Check whether any non-VMP executable section has E8 rel32 calls into a VMP section.
	// (Note: Virtualized/mutated functions in Case A + Mut/Virt like sample 17 also have
	// E8/E9 into .vmp0, so we do NOT treat E8->VMP alone as Case B when outer imports match!)
	hasDirectExtra := directNotInOuter > 0

	// Count writes inside VMP sections that are NOT simply the outer PE's own IAT in .vmp1/.vmp2.
	// Note: WinEnv.WrittenSlots may include outer IAT population or only runtime CPU writes;
	// excluding img.Imports' own outer IATRVAs avoids ever mistaking Case A for Case B!
	outerThunkRVAs := make(map[uint32]bool, len(img.Imports))
	for _, imp := range img.Imports {
		if imp.IATRVA != 0 {
			outerThunkRVAs[imp.IATRVA] = true
		}
	}
	vmpWrittenCount := 0
	for rva := range env.WrittenSlots {
		if outerThunkRVAs[rva] {
			continue
		}
		if idx := img.SectionOfRVA(rva); idx >= 0 && vmpIdxSet[idx] {
			vmpWrittenCount++
		}
	}

	// Also exclude outer IAT RVAs from triggering false Case B if a VMP loader wrote
	// non-import runtime globals into VMP sections; specifically check whether VMP writes
	// landed in VMPCodeIdx (e.g. .vmp0 encrypted IAT slots) vs loader scratch/data.
	// If DirectSlots covers >= 50% of outer imports with zero extra non-outer APIs and
	// outer PE was NOT stripped to decoys, treat as Case A unless VMPCodeIdx received many
	// encrypted import-slot writes.
	vmpCodeWritten := 0
	if vmpInfo.VMPCodeIdx >= 0 && vmpInfo.VMPCodeIdx < len(img.Sections) {
		for rva := range env.WrittenSlots {
			if outerThunkRVAs[rva] {
				continue
			}
			if img.SectionOfRVA(rva) == vmpInfo.VMPCodeIdx {
				vmpCodeWritten++
			}
		}
	}

	// Determine if outer PE Import Directory itself lives in a VMP section.
	impDirRVA := img.DataDirs[pe.DirImport].RVA
	impDirSec := img.SectionOfRVA(impDirRVA)
	impDirInVMP := impDirRVA != 0 && impDirSec >= 0 && vmpIdxSet[impDirSec]

	// Case A strong signal:
	// Packed binary (or outer import dir moved into VMP) where:
	//  - DirectSlots in original sections cover the outer imports (directInOuter > 0), AND
	//  - Zero extra non-outer APIs were dynamically resolved into DirectSlots (directNotInOuter == 0), AND
	//  - Outer PE is NOT stripped to decoys (!vmpInfo.HasImportProt), AND
	//  - Either directInOuter covers virtually all outer imports (allowing for 1-2 unused/merged slots)
	//    and no encrypted import slots were written into VMPCodeIdx.
	outerTotal := len(outerKeys)
	if !vmpInfo.HasImportProt && !hasDirectExtra && outerTotal > 0 && directInOuter > 0 {
		// In Case A, VMP copies the full outer IAT via IAT_COPY_INFO into original sections.
		// Note: During LZMA unpacking, the VMP loader may also decompress .vmp0 (which writes
		// into VMPCodeIdx if WinEnv tracks all writes, OR WinEnv.WrittenSlots only tracks
		// import-slot writes / post-unpack writes). Checking that directInOuter covers the
		// outer imports (e.g. >= 80% of outerTotal) is the sharpest Case A separator, because
		// in Case B (like Delphi 13), outer imports are decoys that are NOT copied into original
		// IAT slots via IAT_COPY_INFO (directInOuter == 0 or tiny while directNotInOuter > 0).
		if directInOuter*5 >= outerTotal*4 {
			return true, false
		}
		if directInOuter*2 >= outerTotal && vmpCodeWritten == 0 && vmpWrittenCount == 0 {
			return true, false
		}
	}

	// If vmpInfo.HasImportProt is true, or DirectSlots contains APIs absent from outer PE imports,
	// or outer PE is tiny/decoy-only while VMP sections received slot writes, classify as Case B!
	if vmpInfo.HasImportProt || hasDirectExtra || (vmpCodeWritten > 0 && directInOuter*2 < outerTotal) || (vmpWrittenCount > 0 && directInOuter == 0) {
		return false, true
	}

	// If outer Import Directory was moved into a VMP section (packed binary) and we recovered
	// direct slots covering it cleanly, treat as Case A.
	if (vmpInfo.HasPacker || impDirInVMP) && directInOuter > 0 && directInOuter*2 >= outerTotal {
		return true, false
	}

	// If packed with outer imports intact and zero VMP thunk writes, treat as Case A;
	// if outer imports are missing/tiny while EP was in VMP, treat as Case B so thunk scanner runs.
	if vmpInfo.HasPacker && outerTotal > 0 && len(directSlots) > 0 {
		return true, false
	}
	if impDirInVMP || vmpInfo.HasPacker {
		return false, true
	}

	return false, false
}

// resolveStaticFallback handles binaries where WinEnv did not run (e.g., legacy VMP 2.x/3.9
// static unpack where original sections were decompressed without EP emulation, or virt-only
// binaries like samples 15/16 where EP was never moved into a VMP section and the original
// Import Directory remained intact).
func resolveStaticFallback(
	img *pe.Image,
	vmpInfo pe.VMPSectionInfo,
	vmpIdxSet map[int]bool,
	res *TableResult,
) (*TableResult, error) {
	impDir := img.DataDirs[pe.DirImport]
	impDirSec := img.SectionOfRVA(impDir.RVA)
	impDirInOrig := impDir.RVA != 0 && impDirSec >= 0 && !vmpIdxSet[impDirSec]

	// If the PE still has an intact Import Directory in an original (non-VMP) section,
	// reconstruct DirectSlots directly from img.Imports using each entry's IATRVA.
	if impDirInOrig && len(img.Imports) > 0 {
		slots := make([]DirectSlot, 0, len(img.Imports))
		seen := make(map[uint32]bool, len(img.Imports))
		for _, imp := range img.Imports {
			if imp.IATRVA == 0 || seen[imp.IATRVA] {
				continue
			}
			secIdx := img.SectionOfRVA(imp.IATRVA)
			if secIdx < 0 || vmpIdxSet[secIdx] {
				continue
			}
			seen[imp.IATRVA] = true
			slots = append(slots, DirectSlot{
				SlotRVA: imp.IATRVA,
				API: x86.ResolvedAPI{
					DLL:       imp.DLL,
					Name:      imp.Name,
					Ordinal:   imp.Ordinal,
					ByOrdinal: imp.ByOrdinal,
				},
			})
		}
		sort.Slice(slots, func(i, j int) bool {
			return slots[i].SlotRVA < slots[j].SlotRVA
		})
		res.DirectSlots = slots
		res.IsCaseA = len(slots) > 0 && !vmpInfo.HasImportProt
		res.IsCaseB = vmpInfo.HasImportProt
		return res, nil
	}

	// If outer Import Directory lives in a VMP section (legacy static unpack without EP run),
	// classify conservatively based on vmpInfo so downstream code knows whether imports still
	// need fixing.
	if vmpInfo.HasImportProt {
		res.IsCaseB = true
	} else if vmpInfo.HasPacker && len(img.Imports) > 0 {
		res.IsCaseA = true
	}
	return res, nil
}

func normalizeDLL(dll string) string {
	// ASCII lowercase without allocating extra regex/strings overhead.
	b := make([]byte, len(dll))
	for i := 0; i < len(dll); i++ {
		c := dll[i]
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		b[i] = c
	}
	return string(b)
}

func tableAPIKey(dll, name string, ord uint16, byOrd bool) string {
	d := normalizeDLL(dll)
	if byOrd {
		return fmt.Sprintf("%s#%d", d, ord)
	}
	return d + "!" + name
}
