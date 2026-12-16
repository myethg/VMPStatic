package pe

import (
	"math"
	"strings"
)

// knownOrigSectionNames covers standard compiler/linker section names across MSVC, MinGW/GCC,
// Go, Rust, Delphi, FPC, MASM, NASM, and Windows PE standard data sections.
var knownOrigSectionNames = map[string]bool{
	".text":    true,
	"code":     true,
	".code":    true,
	".rdata":   true,
	".data":    true,
	"data":     true,
	".bss":     true,
	"bss":      true,
	".idata":   true,
	".edata":   true,
	".pdata":   true,
	".xdata":   true,
	".rsrc":    true,
	".reloc":   true,
	".tls":     true,
	".crt":     true,
	".init":    true,
	".fini":    true,
	".ctors":   true,
	".dtors":   true,
	".eh_fram": true,
	".symtab":  true,
	".debug_g": true,
	".zdebug_": true,
	".00cfg":   true,
	".gfids":   true,
	".giats":   true,
	".gljmp":   true,
	".didat":   true,
	".sxdata":  true,
	".sdbid":   true,
	".arch":    true,
	".sdata":   true,
	".srdata":  true,
	".vmpiat":  true,
	".devirt":  true,
	// Delphi / Borland / FPC standard sections
	"itext": true,
	".itext": true,
}

func isStandardNonVMPSection(name string) bool {
	if name == "" {
		return false
	}
	lower := strings.ToLower(name)
	if knownOrigSectionNames[lower] {
		return true
	}
	// MinGW / Go long COFF string-table section names (e.g. "/4", "/19") and DWARF debug sections
	if strings.HasPrefix(lower, "/") ||
		strings.HasPrefix(lower, ".debug") ||
		strings.HasPrefix(lower, ".zdebug") ||
		strings.HasPrefix(lower, ".gnu") {
		return true
	}
	return false
}

func isTrailingDataSection(img *Image, idx int) bool {
	s := &img.Sections[idx]
	lower := strings.ToLower(s.Name)
	if lower == ".rsrc" || lower == ".reloc" {
		return true
	}
	rsrc := img.DataDirs[DirResource]
	if rsrc.RVA != 0 && img.SectionOfRVA(rsrc.RVA) == idx && (s.Characteristics&SCN_MEM_EXECUTE) == 0 {
		return true
	}
	reloc := img.DataDirs[DirBaseReloc]
	if reloc.RVA != 0 && img.SectionOfRVA(reloc.RVA) == idx && (s.Characteristics&SCN_MEM_EXECUTE) == 0 {
		return true
	}
	return false
}

func isClassicVMPName(name string) bool {
	lower := strings.ToLower(name)
	return strings.HasPrefix(lower, ".vmp")
}

// sectionEntropy computes Shannon entropy over raw bytes backing a section (or mapped Mem bytes if unbacked).
func (img *Image) sectionEntropy(idx int) float64 {
	s := &img.Sections[idx]
	var data []byte
	if s.SizeOfRawData > 0 && uint64(s.PointerToRawData) < uint64(len(img.Raw)) {
		end := uint64(s.PointerToRawData) + uint64(s.SizeOfRawData)
		if end > uint64(len(img.Raw)) {
			end = uint64(len(img.Raw))
		}
		data = img.Raw[s.PointerToRawData:end]
	} else {
		return 0
	}
	if len(data) == 0 {
		return 0
	}
	// Sample up to 256 KB across the section for speed while remaining accurate on huge sections.
	var freq [256]uint64
	n := len(data)
	step := 1
	if n > 262144 {
		step = n / 262144
	}
	var total uint64
	for i := 0; i < n; i += step {
		freq[data[i]]++
		total++
	}
	if total == 0 {
		return 0
	}
	inv := 1.0 / float64(total)
	var ent float64
	for _, c := range freq {
		if c == 0 {
			continue
		}
		p := float64(c) * inv
		ent -= p * math.Log2(p)
	}
	return ent
}

// findSequentialPrefixGroup detects a run of sections sharing a common base prefix with
// sequential single-digit suffixes (e.g. ".sec0", ".sec1", ".sec2" or ".abc0" .. ".abc3").
// Returns the set of section indices belonging to that prefix group if at least 2 members exist
// and one of them is executable or contains EP.
func findSequentialPrefixGroup(img *Image, epSec int) map[int]bool {
	type groupInfo struct {
		indices []int
		digits  map[byte]bool
		hasExec bool
		hasEP   bool
	}
	groups := make(map[string]*groupInfo)
	for i := range img.Sections {
		name := img.Sections[i].Name
		if len(name) < 2 {
			continue
		}
		last := name[len(name)-1]
		if last < '0' || last > '9' {
			continue
		}
		prefix := name[:len(name)-1]
		// Avoid false positives on standard compiler sections if any ever ended in a digit.
		if isStandardNonVMPSection(name) {
			continue
		}
		g := groups[prefix]
		if g == nil {
			g = &groupInfo{digits: make(map[byte]bool)}
			groups[prefix] = g
		}
		g.indices = append(g.indices, i)
		g.digits[last] = true
		if (img.Sections[i].Characteristics & SCN_MEM_EXECUTE) != 0 {
			g.hasExec = true
		}
		if i == epSec {
			g.hasEP = true
		}
	}

	best := make(map[int]bool)
	for _, g := range groups {
		if len(g.indices) < 2 {
			continue
		}
		if !g.digits['0'] || !g.digits['1'] {
			continue
		}
		if !g.hasExec && !g.hasEP {
			continue
		}
		for _, idx := range g.indices {
			best[idx] = true
		}
	}
	return best
}

// ClassifyVMP performs section-name-agnostic VMProtect detection and section classification.
// It reliably identifies VMP sections even when renamed or completely randomized
// (e.g. .sec0/.sec1/.sec2, .abc0..3, .qvizg/.pap79/.ompsd).
func (img *Image) ClassifyVMP() VMPSectionInfo {
	info := VMPSectionInfo{
		VMPCodeIdx:   -1,
		VMPLoaderIdx: -1,
	}
	n := len(img.Sections)
	if n == 0 {
		return info
	}

	epSec := img.SectionOfRVA(img.EntryPoint)
	impSec := -1
	if img.DataDirs[DirImport].RVA != 0 {
		impSec = img.SectionOfRVA(img.DataDirs[DirImport].RVA)
	}
	iatSec := -1
	if img.DataDirs[DirIAT].RVA != 0 {
		iatSec = img.SectionOfRVA(img.DataDirs[DirIAT].RVA)
	}

	// Count unbacked original-like sections (SizeOfRawData == 0, VirtualSize > 0, not pure .bss).
	// In VMP packed binaries, section 0 (.text) and all original sections before VMP loader have SizeOfRawData == 0.
	unbackedOrigCode := 0
	unbackedCount := 0
	for i := range img.Sections {
		s := &img.Sections[i]
		if s.SizeOfRawData == 0 && s.VirtualSize > 0 {
			isPureBSS := strings.EqualFold(s.Name, ".bss") ||
				strings.EqualFold(s.Name, "bss") ||
				((s.Characteristics & (SCN_CNT_UNINIT_DATA | SCN_CNT_CODE | SCN_CNT_INIT_DATA)) == SCN_CNT_UNINIT_DATA)
			if !isPureBSS {
				unbackedCount++
				if i == 0 || (s.Characteristics&SCN_MEM_EXECUTE) != 0 {
					unbackedOrigCode++
				}
			}
		}
	}
	hasPackedLayout := unbackedOrigCode > 0 && unbackedCount >= 2

	// Check sequential numbered custom prefix groups (e.g. .vmp0/.vmp1/.vmp2, .sec0/.sec1/.sec2, .abc0..3).
	seqGroup := findSequentialPrefixGroup(img, epSec)

	vmpSet := make(map[int]bool)

	// Rule 1: Explicit .vmp* names (classic default VMP naming, including single-section virt-only .vmp0).
	for i := range img.Sections {
		if isClassicVMPName(img.Sections[i].Name) {
			vmpSet[i] = true
		}
	}

	// Rule 2: Sequential numbered prefix group (.sec0/.sec1/.sec2, .abc0..3, etc.)
	// Note: In Go binaries with renamed sections (.abc0..3), VMP sometimes renames original `.reloc` to `.abc0`
	// (with non-exec read-only characteristics) right before `.symtab`, while real VMP sections are `.abc1`, `.abc2`, `.abc3`.
	// Including all prefix group members is consistent with VMP's own naming (and `.abc0` is unbacked replaced reloc).
	if len(seqGroup) > 0 {
		for idx := range seqGroup {
			// Verify it's actually VMP-like (either packed layout, EP in group, or large high-entropy executable section).
			if hasPackedLayout || (epSec >= 0 && seqGroup[epSec]) || img.sectionEntropy(idx) >= 6.8 {
				vmpSet[idx] = true
			}
		}
	}

	// Rule 3: Section-name-agnostic structural detection (handles completely random per-section names
	// like .qvizg / .pap79 / .ompsd in sample 20, or any renamed single/multi VMP sections).
	epInLaterSec := epSec > 0 && !isStandardNonVMPSection(img.Sections[epSec].Name)
	epIsLargeHighEnt := false
	if epSec > 0 {
		epS := &img.Sections[epSec]
		ent := img.sectionEntropy(epSec)
		if ent >= 7.0 && epS.SizeOfRawData >= 0x10000 {
			epIsLargeHighEnt = true
		}
	}

	// Detect structural VMP loader triad or pair around EP:
	//   - [optional] large executable code/VM section before loader (unbacked if packed, backed if unpack/iat-only)
	//   - [optional] small RW IAT/data stub section immediately before loader (often DataDirs[DirIAT] lives here, raw <= 0x4000)
	//   - loader section containing EP (often also contains DataDirs[DirImport], large & high entropy, executable)
	if epSec > 0 && (hasPackedLayout || epIsLargeHighEnt || (epInLaterSec && impSec == epSec)) {
		vmpSet[epSec] = true

		// Walk backwards from epSec to capture companion VMP sections (IAT stub + VMP code section).
		// Stop before standard sections (like .text/.rdata/.data/.idata/.pdata/.symtab).
		if epSec >= 1 {
			prev := epSec - 1
			ps := &img.Sections[prev]
			// Small RW IAT stub section right before loader (e.g. .vmp1 / .sec1 / .abc2 / .pap79).
			isIATStub := !isStandardNonVMPSection(ps.Name) &&
				(ps.Characteristics&SCN_MEM_WRITE) != 0 &&
				(ps.Characteristics&SCN_MEM_EXECUTE) == 0 &&
				(prev == iatSec || ps.VirtualSize <= 0x10000)
			if isIATStub {
				vmpSet[prev] = true
				// Check the section right before the IAT stub: VMP code/VM section (e.g. .vmp0 / .sec0 / .abc1 / .qvizg).
				if prev >= 1 {
					codeCand := prev - 1
					cs := &img.Sections[codeCand]
					if !isStandardNonVMPSection(cs.Name) &&
						(cs.Characteristics&SCN_MEM_EXECUTE) != 0 &&
						(cs.VirtualSize >= 0x10000 || cs.SizeOfRawData >= 0x10000) {
						vmpSet[codeCand] = true
					}
				}
			} else if !isStandardNonVMPSection(ps.Name) &&
				(ps.Characteristics&SCN_MEM_EXECUTE) != 0 &&
				(ps.VirtualSize >= 0x10000 || ps.SizeOfRawData >= 0x10000) {
				// 2-section VMP layout (e.g. legacy .vmp0 + .vmp1 or stripped IAT stub).
				vmpSet[prev] = true
			}
		}
	}

	// Rule 4: Non-packed virtualization-only with a renamed single VMP section (EP stays in .text,
	// but there's a large non-standard executable section with high entropy after standard sections).
	if len(vmpSet) == 0 && epSec == 0 {
		for i := 1; i < n; i++ {
			s := &img.Sections[i]
			if isStandardNonVMPSection(s.Name) || isTrailingDataSection(img, i) {
				continue
			}
			if (s.Characteristics&SCN_MEM_EXECUTE) != 0 &&
				s.SizeOfRawData >= 0x40000 &&
				img.sectionEntropy(i) >= 6.8 {
				vmpSet[i] = true
			}
		}
	}

	// Exclude any trailing .rsrc / .reloc section from vmpSet just in case.
	for idx := range vmpSet {
		if isTrailingDataSection(img, idx) {
			delete(vmpSet, idx)
		}
	}

	if len(vmpSet) == 0 {
		for i := 0; i < n; i++ {
			info.OrigIndices = append(info.OrigIndices, i)
		}
		return info
	}

	// Note on Go binaries where VMP renamed the original `.reloc` section to `<prefix>0` (e.g. `.vmp0` / `.abc0`)
	// located *between* `.idata` and `.symtab` (non-executable, read-only, small VirtualSize).
	// Keep it in VMPIndices only if it's truly a VMP section; wait — in Go binaries, `.vmp0`/`.abc0` IS the
	// compressed original `.reloc` (its RVA matches raw `.reloc` and it has `SCN_MEM_READ` without `EXECUTE`).
	// Keeping non-exec `.vmp0`/`.abc0` before `.symtab` as VMP vs Orig:
	// Let's check! In Go binaries, original `.reloc` was renamed to `.vmp0`/`.abc0` (and VMP created a new `.reloc` at the end),
	// so `.vmp0`/`.abc0` is NOT needed at runtime and is NOT an original code/data section, EXCEPT Wait: does Go access `.reloc`? No!
	// Even better: classify `VMPCodeIdx` and `VMPLoaderIdx` accurately using executable/EP semantics!

	for i := 0; i < n; i++ {
		if vmpSet[i] {
			info.VMPIndices = append(info.VMPIndices, i)
		} else {
			info.OrigIndices = append(info.OrigIndices, i)
		}
	}

	// Determine VMPLoaderIdx and VMPCodeIdx.
	if epSec >= 0 && vmpSet[epSec] {
		info.VMPLoaderIdx = epSec
	}

	// Find VMPCodeIdx:
	// - If VMPLoaderIdx is set, prefer an executable VMP section *before* VMPLoaderIdx (typically the large VM/thunk section,
	//   e.g. .vmp0 in 3-sec layout, .vmp1 in 4-sec Go layout, .sec0 in sample 18, .abc1 in sample 19, .qvizg in sample 20).
	// - If none exists before VMPLoaderIdx (e.g. single-section VMP loader), fall back to VMPLoaderIdx.
	// - If VMPLoaderIdx is -1 (virt-only, EP in .text), pick the largest executable VMP section.
	bestCodeIdx := -1
	var bestCodeSize uint32
	for _, idx := range info.VMPIndices {
		if idx == info.VMPLoaderIdx {
			continue
		}
		s := &img.Sections[idx]
		if (s.Characteristics & SCN_MEM_EXECUTE) == 0 {
			continue
		}
		sz := s.VirtualSize
		if s.SizeOfRawData > sz {
			sz = s.SizeOfRawData
		}
		if bestCodeIdx == -1 || sz > bestCodeSize {
			bestCodeIdx = idx
			bestCodeSize = sz
		}
	}
	if bestCodeIdx != -1 {
		info.VMPCodeIdx = bestCodeIdx
	} else if info.VMPLoaderIdx != -1 {
		info.VMPCodeIdx = info.VMPLoaderIdx
	}

	// Determine HasPacker:
	// Original sections (especially section 0 / .text) have SizeOfRawData == 0 & VirtualSize > 0,
	// OR EP is in a VMP loader section after unbacked non-BSS original sections.
	origUnbacked := 0
	for _, idx := range info.OrigIndices {
		s := &img.Sections[idx]
		if s.SizeOfRawData == 0 && s.VirtualSize > 0 {
			isPureBSS := strings.EqualFold(s.Name, ".bss") ||
				strings.EqualFold(s.Name, "bss") ||
				((s.Characteristics & (SCN_CNT_UNINIT_DATA | SCN_CNT_CODE | SCN_CNT_INIT_DATA)) == SCN_CNT_UNINIT_DATA)
			if !isPureBSS {
				origUnbacked++
			}
		}
	}
	if origUnbacked > 0 && info.VMPLoaderIdx >= 0 {
		info.HasPacker = true
	}

	// Determine HasImportProt:
	// When EP is in a VMP section and outer PE Import Directory is present:
	// VMP ImportProtection strips every DLL descriptor down to 1-2 decoy imports per DLL (typically 1;
	// occasionally 2 in Delphi when the same DLL has multiple descriptors or 2 decoys).
	if info.VMPLoaderIdx >= 0 && img.DataDirs[DirImport].RVA != 0 {
		info.HasImportProt = detectImportProtection(img)
	}

	// Determine VersionHint heuristically from structure & EP patterns.
	info.VersionHint = inferVersionHint(img, &info)

	return info
}

// detectImportProtection checks whether every outer PE Import Descriptor has <= 2 thunks
// (the signature of VMP ImportProtection, which leaves 1-2 decoy imports per descriptor just so
// the Windows loader maps each required DLL).
func detectImportProtection(img *Image) bool {
	impDir := img.DataDirs[DirImport]
	if impDir.RVA == 0 {
		return false
	}
	ptrSz := uint32(img.PtrSize())
	descCount := 0
	maxPerDesc := 0
	totalImports := 0

	for d := uint32(0); d < 4096; d++ {
		descRVA := impDir.RVA + d*20
		if uint64(descRVA)+20 > uint64(len(img.Mem)) {
			break
		}
		oft, _ := img.readU32RVA(descRVA)
		nameRVA, _ := img.readU32RVA(descRVA + 12)
		ft, _ := img.readU32RVA(descRVA + 16)
		if oft == 0 && nameRVA == 0 && ft == 0 {
			break
		}
		if nameRVA == 0 {
			continue
		}
		thunkRVA := oft
		if thunkRVA == 0 {
			thunkRVA = ft
		}
		if thunkRVA == 0 {
			continue
		}
		cnt := 0
		for idx := uint32(0); idx < 4096; idx++ {
			cur := thunkRVA + idx*ptrSz
			var v uint64
			var ok bool
			if img.Is64 {
				v, ok = img.readU64RVA(cur)
			} else {
				var v32 uint32
				v32, ok = img.readU32RVA(cur)
				v = uint64(v32)
			}
			if !ok || v == 0 {
				break
			}
			cnt++
		}
		descCount++
		totalImports += cnt
		if cnt > maxPerDesc {
			maxPerDesc = cnt
		}
	}

	if descCount == 0 {
		return false
	}
	return maxPerDesc <= 2 && totalImports > 0
}

func inferVersionHint(img *Image, info *VMPSectionInfo) string {
	// Check if classic 3-section VMP 3.12+ structure exists:
	// [VMPCode (large exec)] + [VMPIATStub (small RW)] + [VMPLoader (huge high-entropy exec, >= 1MB)].
	if info.VMPLoaderIdx >= 0 {
		loader := &img.Sections[info.VMPLoaderIdx]
		hasIATStubBeforeLoader := false
		if info.VMPLoaderIdx >= 1 {
			prev := &img.Sections[info.VMPLoaderIdx-1]
			if (prev.Characteristics&SCN_MEM_WRITE) != 0 &&
				(prev.Characteristics&SCN_MEM_EXECUTE) == 0 &&
				prev.VirtualSize <= 0x10000 {
				hasIATStubBeforeLoader = true
			}
		}
		if hasIATStubBeforeLoader && loader.SizeOfRawData >= 0x200000 {
			return "3.12+"
		}
		if info.VMPCodeIdx >= 0 && info.VMPCodeIdx != info.VMPLoaderIdx && loader.SizeOfRawData >= 0x200000 {
			return "3.12+"
		}
	}

	// Check EP byte signatures from legacy VMP 1.x - 3.x (preserved from main.go).
	epBytes, okEP := img.ReadBytesRVA(img.EntryPoint, 16)
	if okEP && len(epBytes) >= 6 {
		if epBytes[0] == 0x68 && (epBytes[5] == 0xE8 || epBytes[5] == 0xE9) {
			if info.HasPacker && len(info.VMPIndices) >= 2 {
				return "3.x"
			}
			return "2.x-3.x"
		}
		if epBytes[0] == 0x9C && (epBytes[1] == 0xE9 || epBytes[1] == 0xFF || epBytes[1] == 0xE8) {
			return "2.x-3.x"
		}
	}

	// Virt-only VMP 3.x+ tends to have large high-entropy .vmp0 (>= 1MB).
	if info.VMPCodeIdx >= 0 && img.Sections[info.VMPCodeIdx].SizeOfRawData >= 0x100000 {
		return "3.x+"
	}
	return "3.x"
}
