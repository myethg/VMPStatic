package iat

import (
	"encoding/binary"
	"fmt"
	"sort"
	"strings"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/unpack"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const (
	// x86 PE32 IMAGE_REL_BASED_HIGHLOW relocation type.
	relocTypeHighLow uint8 = 3

	// Ordinal import flag bits in thunk entries.
	ordinalFlag64 uint64 = 0x8000000000000000
	ordinalFlag32 uint32 = 0x80000000
)

// importKey canonically identifies a unique (DLL, Function/Ordinal) import.
type importKey struct {
	dllLower  string
	byOrdinal bool
	ordinal   uint16
	name      string
}

func makeImportKey(api x86.ResolvedAPI) importKey {
	k := importKey{
		dllLower:  strings.ToLower(strings.TrimSpace(api.DLL)),
		byOrdinal: api.ByOrdinal,
	}
	if api.ByOrdinal {
		k.ordinal = api.Ordinal
	} else {
		k.name = api.Name
	}
	return k
}

// importRun represents one IMAGE_IMPORT_DESCRIPTOR's contiguous IAT array.
// When inPlace is true, FirstThunk points directly to an existing original
// section RVA (DirectSlots); otherwise FirstThunk points into .vmpiat.
type importRun struct {
	dll        string
	dllLower   string
	inPlace    bool
	firstThunk uint32 // non-zero when inPlace == true; assigned during layout otherwise
	apis       []x86.ResolvedAPI
	slotRVAs   []uint32 // exact RVA of each API's IAT slot
}

// stubTrampoline describes a 6-byte `FF 25 <disp/va>` trampoline allocated inside
// .vmpiat when a legacy 5-byte E8/E9 site cannot fit a 6-byte FF 15/FF 25 in place.
type stubTrampoline struct {
	slotRVA uint32
	stubRVA uint32
}

// Fix orchestrates import table recovery (Case A direct slots + Case B thunks),
// builds a clean .vmpiat section (IDT + INT + Hint/Name + DLL strings + new IAT
// slots for thunk-only APIs while preserving in-place DirectSlot FirstThunk RVAs),
// patches all resolved .text CALL/JMP/MOV sites (with x86 HIGHLOW relocs), updates
// PE DataDirectories and EntryPoint, and determines whether VMP sections can be
// stripped safely.
func Fix(img *pe.Image, unpackRes *unpack.Result, opts FixOptions) (*FixResult, error) {
	if img == nil {
		return nil, fmt.Errorf("iat: nil PE image")
	}

	var vmpInfo pe.VMPSectionInfo
	var env *x86.WinEnv
	if unpackRes != nil {
		vmpInfo = unpackRes.VMPInfo
		env = unpackRes.WinEnv
	}
	if len(vmpInfo.VMPIndices) == 0 && len(vmpInfo.OrigIndices) == 0 {
		vmpInfo = img.ClassifyVMP()
	}

	// Step 1: Run (or reuse) EP loader & collect DirectSlots + OEP + mode classification.
	tableRes, err := ResolveImportTable(img, env, vmpInfo, 0)
	if err != nil {
		return nil, fmt.Errorf("iat: resolve import table: %w", err)
	}
	if tableRes.WinEnv != nil {
		env = tableRes.WinEnv
	}

	res := &FixResult{
		OEP: tableRes.OEP,
	}
	if res.OEP == 0 && unpackRes != nil && unpackRes.OEP != 0 {
		res.OEP = unpackRes.OEP
	}
	if res.OEP == 0 {
		res.OEP = img.EntryPoint
	}

	// Step 2: Resolve protected import thunks in original executable sections when
	// ImportProtection is active or VMP code sections are present with an active WinEnv.
	var resolvedSites []ResolvedSite
	var unresolvedCount int
	if env != nil && (tableRes.IsCaseB || len(vmpInfo.VMPIndices) > 0) {
		sites, unres, err := ResolveImportThunks(img, env, vmpInfo, opts.Workers)
		if err != nil {
			return nil, fmt.Errorf("iat: resolve import thunks: %w", err)
		}
		resolvedSites = sites
		unresolvedCount = unres
	}
	res.UnresolvedSites = unresolvedCount
	res.DirectSlots = len(tableRes.DirectSlots)

	// Check whether any import repair is actually needed.
	vmpIdxSet := makeIndexSet(vmpInfo.VMPIndices)
	epSecIdx := img.SectionOfRVA(img.EntryPoint)
	epInVMP := epSecIdx >= 0 && vmpIdxSet[epSecIdx]
	impSecIdx := img.SectionOfRVA(img.DataDirs[pe.DirImport].RVA)
	impInVMP := impSecIdx >= 0 && vmpIdxSet[impSecIdx]

	if len(tableRes.DirectSlots) == 0 && len(resolvedSites) == 0 {
		// Nothing to rebuild (e.g. virt-only PE whose original Import Directory is intact).
		if epInVMP && res.OEP != 0 && res.OEP != img.EntryPoint {
			img.EntryPoint = res.OEP
		}
		res.Imports = img.ParseImports()
		res.TotalImports = len(res.Imports)
		res.DLLCount = countDistinctDLLs(res.Imports)
		res.CanStripVMP = canStripVMPSections(img, vmpInfo, vmpIdxSet, res.OEP)
		res.Fixed = !impInVMP && len(res.Imports) > 0
		return res, nil
	}

	// Step 3: Build unified import runs (in-place DirectSlots + .vmpiat thunk slots).
	ptrSize := uint32(img.PtrSize())
	if ptrSize == 0 {
		if img.Is64 {
			ptrSize = 8
		} else {
			ptrSize = 4
		}
	}

	runs, apiToSlot, newAPIRunIndices := buildImportRuns(img, tableRes.DirectSlots, resolvedSites, ptrSize)
	if len(runs) == 0 {
		res.CanStripVMP = canStripVMPSections(img, vmpInfo, vmpIdxSet, res.OEP)
		return res, nil
	}

	// Determine whether any resolved site requires a 5-byte trampoline stub in .vmpiat.
	needExecStubs := false
	for _, s := range resolvedSites {
		if needsTrampoline(img.Is64, s) {
			needExecStubs = true
			break
		}
	}

	// Compute the exact RVA that AppendSection will assign to `.vmpiat`.
	vmpiatRVA := nextSectionRVA(img)

	// Step 4: Layout `.vmpiat` payload and obtain exact RVAs for all new IAT slots,
	// IDT, INTs, Hint/Name entries, DLL names, optional TLS directory copy (if VMP
	// relocated DirTLS into a VMP section!), and optional 5-byte trampoline stubs.
	layout := layoutVMPIAT(img, vmpiatRVA, ptrSize, runs, newAPIRunIndices, resolvedSites, apiToSlot, needExecStubs, vmpIdxSet)

	// Append `.vmpiat` section to the PE image.
	chars := uint32(pe.SCN_CNT_INIT_DATA | pe.SCN_MEM_READ | pe.SCN_MEM_WRITE)
	if needExecStubs {
		chars |= pe.SCN_CNT_CODE | pe.SCN_MEM_EXECUTE
	}
	actualRVA, _ := img.AppendSection(".vmpiat", layout.data, chars)
	if actualRVA != vmpiatRVA {
		// Defensive recomputation in case AppendSection aligned differently than predicted.
		layout = layoutVMPIAT(img, actualRVA, ptrSize, runs, newAPIRunIndices, resolvedSites, apiToSlot, needExecStubs, vmpIdxSet)
		img.WriteBytesRVA(actualRVA, layout.data)
		vmpiatRVA = actualRVA
	}

	// Write disk-image thunk values (Hint/Name RVAs or ordinal flags) into in-place DirectSlot RVAs,
	// and ensure containing sections are writable so Windows/Wine can bind all IAT slots cleanly.
	applyInPlaceThunks(img, ptrSize, runs, layout.inPlaceThunks)

	// Step 5: Patch all resolved `.text` CALL/JMP/MOV sites and collect x86 relocations.
	patchedCount, addedRelocs, patchErr := patchResolvedSites(img, resolvedSites, apiToSlot, layout.stubs)
	if patchErr != nil {
		return nil, patchErr
	}
	// If any 5-byte trampoline stubs or relocated TLS pointers were created inside `.vmpiat`,
	// record their base relocations too.
	if !img.Is64 && len(layout.stubRelocs) > 0 {
		addedRelocs = append(addedRelocs, layout.stubRelocs...)
	}
	if len(layout.tlsRelocs) > 0 {
		addedRelocs = append(addedRelocs, layout.tlsRelocs...)
	}
	// CRITICAL x86 ASLR guardrail: only retain new HIGHLOW relocs if the binary actually has an
	// existing .reloc table AND DYNAMIC_BASE enabled. If .reloc was stripped (e.g. StripFixups),
	// emitting a partial .reloc table would enable ASLR without relocating existing .text/.data
	// absolute VAs — instead clear DllCharDynamicBase and leave AddedRelocs empty!
	if !img.Is64 {
		hasReloc := img.DataDirs[pe.DirBaseReloc].RVA != 0 && img.DataDirs[pe.DirBaseReloc].Size >= 8
		if !hasReloc || (img.DllChars&pe.DllCharDynamicBase) == 0 {
			img.DllChars &^= pe.DllCharDynamicBase
			addedRelocs = nil
		}
	}

	// Step 6: Update PE DataDirectories and EntryPoint.
	img.DataDirs[pe.DirImport] = pe.DataDir{
		RVA:  layout.idtRVA,
		Size: layout.idtSize,
	}
	if layout.iatSize > 0 {
		img.DataDirs[pe.DirIAT] = pe.DataDir{
			RVA:  layout.iatRVA,
			Size: layout.iatSize,
		}
	}
	if layout.tlsRVA != 0 && layout.tlsSize != 0 {
		img.DataDirs[pe.DirTLS] = pe.DataDir{
			RVA:  layout.tlsRVA,
			Size: layout.tlsSize,
		}
	}
	// Clear Bound Import directory since import table was rebuilt.
	img.DataDirs[pe.DirBoundImp] = pe.DataDir{}

	// Step 7: Check whether any live non-IAT references from original code into VMP sections remain.
	canStrip := canStripVMPSections(img, vmpInfo, vmpIdxSet, res.OEP)

	// Update EntryPoint to recovered OEP when valid.
	if res.OEP != 0 && img.SectionOfRVA(res.OEP) >= 0 {
		img.EntryPoint = res.OEP
	}

	// Populate FixResult summary.
	res.Fixed = true
	res.PatchedSites = patchedCount
	res.AddedRelocs = addedRelocs
	res.CanStripVMP = canStrip
	res.IATSectionRVA = vmpiatRVA
	res.IDTRVA = layout.idtRVA
	res.Imports = layout.importEntries
	res.TotalImports = len(layout.importEntries)
	res.DLLCount = countDistinctDLLs(layout.importEntries)

	return res, nil
}

// buildImportRuns organizes DirectSlots into contiguous per-DLL in-place runs and
// deduplicates thunk-resolved APIs into fresh .vmpiat runs (reusing an existing
// DirectSlot RVA whenever the exact (DLL, API) already exists in-place).
func buildImportRuns(
	img *pe.Image,
	directSlots []DirectSlot,
	resolvedSites []ResolvedSite,
	ptrSize uint32,
) (runs []importRun, apiToSlot map[importKey]uint32, newRunIndices []int) {
	apiToSlot = make(map[importKey]uint32)

	// 1. Sort DirectSlots by SlotRVA and deduplicate exact duplicate RVAs.
	sortedDirect := make([]DirectSlot, 0, len(directSlots))
	for _, ds := range directSlots {
		if ds.SlotRVA == 0 || ds.API.DLL == "" {
			continue
		}
		if !ds.API.ByOrdinal && ds.API.Name == "" {
			continue
		}
		sortedDirect = append(sortedDirect, ds)
	}
	sort.Slice(sortedDirect, func(i, j int) bool {
		return sortedDirect[i].SlotRVA < sortedDirect[j].SlotRVA
	})
	dedupDirect := sortedDirect[:0]
	for _, ds := range sortedDirect {
		if len(dedupDirect) > 0 && dedupDirect[len(dedupDirect)-1].SlotRVA == ds.SlotRVA {
			continue
		}
		dedupDirect = append(dedupDirect, ds)
	}

	// Group contiguous DirectSlots belonging to the same DLL & same section into runs.
	// IMPORTANT: Each in-place run MUST be terminated by a zero pointer word right after
	// its last slot (slotRVA + ptrSize) so the Windows PE loader stops binding at the end
	// of the run! If the word immediately following the last slot is occupied by another
	// DirectSlot (different DLL with zero gap), we check whether a zero terminator already
	// exists or can be safely written; if two different DLLs are literally adjacent with
	// NO zero separator word, Windows loader would read through into the next DLL's slots!
	// In real PE files (MSVC/MinGW/NASM/Go/Rust/Delphi), every per-DLL IAT array is
	// null-terminated with a zero word, so consecutive DLLs are separated by >= 2*ptrSize.
	for i := 0; i < len(dedupDirect); {
		first := dedupDirect[i]
		dllLower := strings.ToLower(strings.TrimSpace(first.API.DLL))
		secIdx := img.SectionOfRVA(first.SlotRVA)

		run := importRun{
			dll:        first.API.DLL,
			dllLower:   dllLower,
			inPlace:    true,
			firstThunk: first.SlotRVA,
			apis:       []x86.ResolvedAPI{first.API},
			slotRVAs:   []uint32{first.SlotRVA},
		}
		j := i + 1
		for j < len(dedupDirect) {
			next := dedupDirect[j]
			prevRVA := dedupDirect[j-1].SlotRVA
			nextDLLLower := strings.ToLower(strings.TrimSpace(next.API.DLL))
			if next.SlotRVA == prevRVA+ptrSize &&
				nextDLLLower == dllLower &&
				img.SectionOfRVA(next.SlotRVA) == secIdx {
				run.apis = append(run.apis, next.API)
				run.slotRVAs = append(run.slotRVAs, next.SlotRVA)
				j++
			} else {
				break
			}
		}

		// Record every API in this in-place run so thunk sites can reuse it if identical.
		for k, api := range run.apis {
			key := makeImportKey(api)
			if _, exists := apiToSlot[key]; !exists {
				apiToSlot[key] = run.slotRVAs[k]
			}
		}
		runs = append(runs, run)
		i = j
	}

	// 2. Collect unique thunk-resolved APIs that do NOT already have a DirectSlot.
	// Preserve deterministic DLL encounter order (sorted by SiteRVA since ResolveImportThunks
	// sorts sites by SiteRVA) and deterministic API order within each DLL.
	sortedSites := make([]ResolvedSite, len(resolvedSites))
	copy(sortedSites, resolvedSites)
	sort.Slice(sortedSites, func(i, j int) bool {
		return sortedSites[i].SiteRVA < sortedSites[j].SiteRVA
	})

	var dllOrder []string
	dllCanonicalName := make(map[string]string)
	dllNewAPIs := make(map[string][]x86.ResolvedAPI)
	seenNewAPI := make(map[importKey]bool)

	for _, site := range sortedSites {
		if site.API.DLL == "" || (!site.API.ByOrdinal && site.API.Name == "") {
			continue
		}
		key := makeImportKey(site.API)
		if _, hasDirect := apiToSlot[key]; hasDirect {
			continue
		}
		if seenNewAPI[key] {
			continue
		}
		seenNewAPI[key] = true

		if _, exists := dllCanonicalName[key.dllLower]; !exists {
			dllCanonicalName[key.dllLower] = site.API.DLL
			dllOrder = append(dllOrder, key.dllLower)
		}
		dllNewAPIs[key.dllLower] = append(dllNewAPIs[key.dllLower], site.API)
	}

	for _, dl := range dllOrder {
		idx := len(runs)
		runs = append(runs, importRun{
			dll:      dllCanonicalName[dl],
			dllLower: dl,
			inPlace:  false,
			apis:     dllNewAPIs[dl],
		})
		newRunIndices = append(newRunIndices, idx)
	}

	return runs, apiToSlot, newRunIndices
}

// iatLayout holds the serialized `.vmpiat` byte buffer and computed RVAs.
type iatLayout struct {
	data          []byte
	idtRVA        uint32
	idtSize       uint32
	iatRVA        uint32
	iatSize       uint32
	tlsRVA        uint32
	tlsSize       uint32
	inPlaceThunks map[uint32]uint64    // DirectSlot RVA -> disk thunk value (Hint/Name RVA or ordinal flag)
	stubs         map[importKey]uint32 // API key -> 6-byte trampoline stub RVA (only when needed)
	stubRelocs    []pe.RelocFixup      // x86 HIGHLOW relocs inside .vmpiat trampoline stubs
	tlsRelocs     []pe.RelocFixup      // base relocs for relocated IMAGE_TLS_DIRECTORY pointer fields
	importEntries []pe.ImportEntry
}

func alignUp32(v, a uint32) uint32 {
	if a <= 1 {
		return v
	}
	return (v + a - 1) &^ (a - 1)
}

func nextSectionRVA(img *pe.Image) uint32 {
	sa := img.SectionAlign
	if sa == 0 {
		sa = 0x1000
	}
	var maxEnd uint32 = sa
	for _, s := range img.Sections {
		sz := s.VirtualSize
		if s.SizeOfRawData > sz {
			sz = s.SizeOfRawData
		}
		end := alignUp32(s.VirtualAddress+sz, sa)
		if end > maxEnd {
			maxEnd = end
		}
	}
	if img.SizeOfImage > maxEnd {
		maxEnd = alignUp32(img.SizeOfImage, sa)
	}
	return maxEnd
}

// layoutVMPIAT builds the complete `.vmpiat` binary layout:
//
//	[0x0000 .. iatEnd)   : New IAT thunk arrays (for non-inPlace runs, null-terminated per run)
//	[idtOff .. idtEnd)   : IMAGE_IMPORT_DESCRIPTOR array (20 bytes per run + 20-byte null terminator)
//	[intOff .. intEnd)   : OriginalFirstThunk (INT) arrays (null-terminated per run)
//	[strOff .. strEnd)   : Null-terminated DLL names + 2-byte aligned IMAGE_IMPORT_BY_NAME structs
//	[stubOff .. stubEnd) : Optional 6-byte `FF 25` trampolines (only if 5-byte legacy sites exist)
func layoutVMPIAT(
	img *pe.Image,
	baseRVA uint32,
	ptrSize uint32,
	runs []importRun,
	newRunIndices []int,
	resolvedSites []ResolvedSite,
	apiToSlot map[importKey]uint32,
	needExecStubs bool,
	vmpIdxSet map[int]bool,
) iatLayout {
	out := iatLayout{
		inPlaceThunks: make(map[uint32]uint64),
		stubs:         make(map[importKey]uint32),
	}

	var buf []byte
	curRVA := func() uint32 {
		return baseRVA + uint32(len(buf))
	}
	padTo := func(align uint32) {
		rem := uint32(len(buf)) % align
		if rem != 0 {
			pad := align - rem
			buf = append(buf, make([]byte, pad)...)
		}
	}

	// 1. Reserve space at offset 0 for new `.vmpiat` IAT arrays (only for non-inPlace runs).
	newIATOffsets := make(map[int]uint32, len(newRunIndices))
	for _, runIdx := range newRunIndices {
		padTo(ptrSize)
		run := &runs[runIdx]
		off := uint32(len(buf))
		newIATOffsets[runIdx] = off
		run.firstThunk = baseRVA + off
		run.slotRVAs = make([]uint32, len(run.apis))
		for k, api := range run.apis {
			slotRVA := baseRVA + off + uint32(k)*ptrSize
			run.slotRVAs[k] = slotRVA
			apiToSlot[makeImportKey(api)] = slotRVA
		}
		// Reserve (len(apis) + 1) * ptrSize bytes (including null terminator).
		buf = append(buf, make([]byte, (len(run.apis)+1)*int(ptrSize))...)
	}
	newIATBytes := uint32(len(buf))

	// 2. Reserve space for IMAGE_IMPORT_DESCRIPTOR[] + 20-byte zero terminator.
	padTo(4)
	idtOff := uint32(len(buf))
	idtSize := uint32((len(runs) + 1) * 20)
	buf = append(buf, make([]byte, idtSize)...)
	out.idtRVA = baseRVA + idtOff
	out.idtSize = idtSize

	// 3. Reserve space for OriginalFirstThunk (INT) arrays for ALL runs (in-place + new).
	intOffsets := make([]uint32, len(runs))
	for i := range runs {
		padTo(ptrSize)
		intOffsets[i] = uint32(len(buf))
		buf = append(buf, make([]byte, (len(runs[i].apis)+1)*int(ptrSize))...)
	}

	// 4. Write deduplicated DLL name strings.
	dllNameRVA := make(map[string]uint32)
	for _, run := range runs {
		if _, ok := dllNameRVA[run.dllLower]; !ok {
			dllNameRVA[run.dllLower] = curRVA()
			buf = append(buf, []byte(run.dll)...)
			buf = append(buf, 0)
		}
	}

	// 5. Write 2-byte-aligned IMAGE_IMPORT_BY_NAME structs (deduplicated per function name)
	// and populate INT, new IAT, and inPlaceThunks maps.
	hintNameRVA := make(map[string]uint32)
	for i, run := range runs {
		intOff := intOffsets[i]
		intBaseRVA := baseRVA + intOff
		iatOff, isNewIAT := newIATOffsets[i]

		for k, api := range run.apis {
			var thunkVal uint64
			if api.ByOrdinal {
				if img.Is64 {
					thunkVal = ordinalFlag64 | uint64(api.Ordinal)
				} else {
					thunkVal = uint64(ordinalFlag32 | uint32(api.Ordinal))
				}
			} else {
				hnRVA, ok := hintNameRVA[api.Name]
				if !ok {
					padTo(2)
					hnRVA = curRVA()
					hintNameRVA[api.Name] = hnRVA
					// 2-byte Hint (0) + Name + NUL terminator.
					buf = append(buf, 0, 0)
					buf = append(buf, []byte(api.Name)...)
					buf = append(buf, 0)
					// Keep 2-byte alignment for subsequent Hint/Name entries.
					if len(buf)%2 != 0 {
						buf = append(buf, 0)
					}
				}
				thunkVal = uint64(hnRVA)
			}

			// Write INT entry.
			putThunk(buf, intOff+uint32(k)*ptrSize, img.Is64, thunkVal)

			if isNewIAT {
				// Pre-fill .vmpiat IAT entry identically to INT (required by PE spec & Wine).
				putThunk(buf, iatOff+uint32(k)*ptrSize, img.Is64, thunkVal)
			} else {
				// Record thunk value to write into the original in-place DirectSlot RVA.
				out.inPlaceThunks[run.slotRVAs[k]] = thunkVal
			}

			out.importEntries = append(out.importEntries, pe.ImportEntry{
				DLL:       run.dll,
				Name:      api.Name,
				Ordinal:   api.Ordinal,
				ByOrdinal: api.ByOrdinal,
				Hint:      0,
				IATRVA:    run.slotRVAs[k],
				INTRVA:    intBaseRVA + uint32(k)*ptrSize,
			})
		}

		// Fill IMAGE_IMPORT_DESCRIPTOR for this run:
		//   +0x00 OriginalFirstThunk
		//   +0x04 TimeDateStamp (0)
		//   +0x08 ForwarderChain (0)
		//   +0x0C Name
		//   +0x10 FirstThunk
		descOff := idtOff + uint32(i)*20
		binary.LittleEndian.PutUint32(buf[descOff+0:], intBaseRVA)
		binary.LittleEndian.PutUint32(buf[descOff+4:], 0)
		binary.LittleEndian.PutUint32(buf[descOff+8:], 0)
		binary.LittleEndian.PutUint32(buf[descOff+12:], dllNameRVA[run.dllLower])
		binary.LittleEndian.PutUint32(buf[descOff+16:], run.firstThunk)
	}

	// 6. Optional 6-byte `FF 25` trampolines for any 5-byte legacy sites that cannot
	// hold a 6-byte `FF 15`/`FF 25` instruction in-place.
	if needExecStubs {
		padTo(16)
		for _, s := range resolvedSites {
			if !needsTrampoline(img.Is64, s) {
				continue
			}
			key := makeImportKey(s.API)
			if _, ok := out.stubs[key]; ok {
				continue
			}
			slotRVA, ok := apiToSlot[key]
			if !ok {
				continue
			}
			stubRVA := curRVA()
			out.stubs[key] = stubRVA
			if img.Is64 {
				disp := int32(int64(slotRVA) - int64(stubRVA+6))
				var stub [6]byte
				stub[0] = 0xFF
				stub[1] = 0x25
				binary.LittleEndian.PutUint32(stub[2:6], uint32(disp))
				buf = append(buf, stub[:]...)
			} else {
				va32 := uint32(img.ImageBase) + slotRVA
				var stub [6]byte
				stub[0] = 0xFF
				stub[1] = 0x25
				binary.LittleEndian.PutUint32(stub[2:6], va32)
				buf = append(buf, stub[:]...)
				out.stubRelocs = append(out.stubRelocs, pe.RelocFixup{
					RVA:  stubRVA + 2,
					Type: relocTypeHighLow,
				})
			}
		}
	}

	// 6b. Preserve IMAGE_TLS_DIRECTORY when VMP relocated DirTLS into a VMP section!
	// Rust/MSVC/Delphi binaries rely on Windows' TLS directory (`gs:[0x58]` / `fs:[0x2C]`)
	// to allocate the thread-local storage slot (`_tls_index`). When VMP packs a binary,
	// it moves IMAGE_TLS_DIRECTORY and its initial template bytes into `.vmp2`, so stripping
	// VMP sections would otherwise zero `DirTLS` and crash Rust/Delphi at first TLS read!
	if dd := img.DataDirs[pe.DirTLS]; dd.RVA != 0 && dd.Size > 0 {
		if tlsSec := img.SectionOfRVA(dd.RVA); tlsSec >= 0 && vmpIdxSet[tlsSec] {
			const relocTypeDir64 uint8 = 10
			if img.Is64 && dd.Size >= 40 {
				if rawTLS, ok := img.ReadBytesRVA(dd.RVA, 40); ok {
					startRaw := binary.LittleEndian.Uint64(rawTLS[0:8])
					endRaw := binary.LittleEndian.Uint64(rawTLS[8:16])
					addrIdx := binary.LittleEndian.Uint64(rawTLS[16:24])
					addrCB := binary.LittleEndian.Uint64(rawTLS[24:32])
					zeroFill := binary.LittleEndian.Uint32(rawTLS[32:36])
					tlsChars := binary.LittleEndian.Uint32(rawTLS[36:40])

					// Copy TLS template data into `.vmpiat` if it currently lives in a VMP section.
					newStart, newEnd := startRaw, endRaw
					if endRaw > startRaw && startRaw >= img.ImageBase {
						tmplRVA := uint32(startRaw - img.ImageBase)
						tmplLen := uint32(endRaw - startRaw)
						if tsec := img.SectionOfRVA(tmplRVA); tsec >= 0 && vmpIdxSet[tsec] && tmplLen <= 1<<20 {
							if tmplBytes, ok := img.ReadBytesRVA(tmplRVA, tmplLen); ok {
								padTo(16)
								copiedRVA := curRVA()
								buf = append(buf, tmplBytes...)
								newStart = img.ImageBase + uint64(copiedRVA)
								newEnd = newStart + uint64(tmplLen)
							}
						}
					}

					// Filter out VMP callbacks if AddressOfCallBacks points into a VMP section;
					// retain original non-VMP callbacks if any exist.
					newCB := addrCB
					if addrCB >= img.ImageBase {
						cbRVA := uint32(addrCB - img.ImageBase)
						if cbSec := img.SectionOfRVA(cbRVA); cbSec >= 0 && vmpIdxSet[cbSec] {
							var keptCBs []uint64
							for k := uint32(0); k < 64; k++ {
								fnVA, ok := img.ReadU64(addrCB + uint64(k*8))
								if !ok || fnVA == 0 {
									break
								}
								if fnSec := img.SectionOfVA(fnVA); fnSec >= 0 && !vmpIdxSet[fnSec] {
									keptCBs = append(keptCBs, fnVA)
								}
							}
							if len(keptCBs) > 0 {
								padTo(8)
								cbArrayRVA := curRVA()
								for _, fnVA := range keptCBs {
									var tmp [8]byte
									binary.LittleEndian.PutUint64(tmp[:], fnVA)
									buf = append(buf, tmp[:]...)
								}
								buf = append(buf, make([]byte, 8)...)
								newCB = img.ImageBase + uint64(cbArrayRVA)
							} else {
								newCB = 0
							}
						}
					}

					padTo(8)
					tlsOff := uint32(len(buf))
					tlsDirRVA := baseRVA + tlsOff
					var dir64 [40]byte
					binary.LittleEndian.PutUint64(dir64[0:8], newStart)
					binary.LittleEndian.PutUint64(dir64[8:16], newEnd)
					binary.LittleEndian.PutUint64(dir64[16:24], addrIdx)
					binary.LittleEndian.PutUint64(dir64[24:32], newCB)
					binary.LittleEndian.PutUint32(dir64[32:36], zeroFill)
					binary.LittleEndian.PutUint32(dir64[36:40], tlsChars)
					buf = append(buf, dir64[:]...)
					out.tlsRVA = tlsDirRVA
					out.tlsSize = 40
					if newStart != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 0, Type: relocTypeDir64})
					}
					if newEnd != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 8, Type: relocTypeDir64})
					}
					if addrIdx != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 16, Type: relocTypeDir64})
					}
					if newCB != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 24, Type: relocTypeDir64})
					}
				}
			} else if !img.Is64 && dd.Size >= 24 {
				if rawTLS, ok := img.ReadBytesRVA(dd.RVA, 24); ok {
					startRaw := binary.LittleEndian.Uint32(rawTLS[0:4])
					endRaw := binary.LittleEndian.Uint32(rawTLS[4:8])
					addrIdx := binary.LittleEndian.Uint32(rawTLS[8:12])
					addrCB := binary.LittleEndian.Uint32(rawTLS[12:16])
					zeroFill := binary.LittleEndian.Uint32(rawTLS[16:20])
					tlsChars := binary.LittleEndian.Uint32(rawTLS[20:24])

					ib32 := uint32(img.ImageBase)
					newStart, newEnd := startRaw, endRaw
					if endRaw > startRaw && startRaw >= ib32 {
						tmplRVA := startRaw - ib32
						tmplLen := endRaw - startRaw
						if tsec := img.SectionOfRVA(tmplRVA); tsec >= 0 && vmpIdxSet[tsec] && tmplLen <= 1<<20 {
							if tmplBytes, ok := img.ReadBytesRVA(tmplRVA, tmplLen); ok {
								padTo(16)
								copiedRVA := curRVA()
								buf = append(buf, tmplBytes...)
								newStart = ib32 + copiedRVA
								newEnd = newStart + tmplLen
							}
						}
					}

					newCB := addrCB
					if addrCB >= ib32 {
						cbRVA := addrCB - ib32
						if cbSec := img.SectionOfRVA(cbRVA); cbSec >= 0 && vmpIdxSet[cbSec] {
							var keptCBs []uint32
							for k := uint32(0); k < 64; k++ {
								fnVA, ok := img.ReadU32(uint64(addrCB) + uint64(k*4))
								if !ok || fnVA == 0 {
									break
								}
								if fnSec := img.SectionOfVA(uint64(fnVA)); fnSec >= 0 && !vmpIdxSet[fnSec] {
									keptCBs = append(keptCBs, fnVA)
								}
							}
							if len(keptCBs) > 0 {
								padTo(4)
								cbArrayRVA := curRVA()
								for _, fnVA := range keptCBs {
									var tmp [4]byte
									binary.LittleEndian.PutUint32(tmp[:], fnVA)
									buf = append(buf, tmp[:]...)
								}
								buf = append(buf, make([]byte, 4)...)
								newCB = ib32 + cbArrayRVA
							} else {
								newCB = 0
							}
						}
					}

					padTo(4)
					tlsOff := uint32(len(buf))
					tlsDirRVA := baseRVA + tlsOff
					var dir32 [24]byte
					binary.LittleEndian.PutUint32(dir32[0:4], newStart)
					binary.LittleEndian.PutUint32(dir32[4:8], newEnd)
					binary.LittleEndian.PutUint32(dir32[8:12], addrIdx)
					binary.LittleEndian.PutUint32(dir32[12:16], newCB)
					binary.LittleEndian.PutUint32(dir32[16:20], zeroFill)
					binary.LittleEndian.PutUint32(dir32[20:24], tlsChars)
					buf = append(buf, dir32[:]...)
					out.tlsRVA = tlsDirRVA
					out.tlsSize = 24
					if newStart != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 0, Type: relocTypeHighLow})
					}
					if newEnd != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 4, Type: relocTypeHighLow})
					}
					if addrIdx != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 8, Type: relocTypeHighLow})
					}
					if newCB != 0 {
						out.tlsRelocs = append(out.tlsRelocs, pe.RelocFixup{RVA: tlsDirRVA + 12, Type: relocTypeHighLow})
					}
				}
			}
		}
	}

	// Compute DataDirectory[DirIAT].
	// - If all IAT slots are in `.vmpiat`, cover `.vmpiat` IAT cleanly.
	// - If all IAT slots are in-place (Case A), cover the contiguous in-place IAT bounding range
	//   (provided all in-place slots lie inside the same section).
	// - If mixed (Go/Rust Case B with direct `.data` slots + new `.vmpiat` slots), point DirIAT
	//   to `.vmpiat`'s IAT (and applyInPlaceThunks ensures the in-place section is writable).
	if newIATBytes > 0 {
		out.iatRVA = baseRVA
		out.iatSize = newIATBytes
	} else {
		minRVA, maxEnd, ok := inPlaceIATRange(img, runs, ptrSize)
		if ok {
			out.iatRVA = minRVA
			out.iatSize = maxEnd - minRVA
		}
	}

	out.data = buf
	return out
}

func putThunk(buf []byte, off uint32, is64 bool, val uint64) {
	if is64 {
		binary.LittleEndian.PutUint64(buf[off:off+8], val)
	} else {
		binary.LittleEndian.PutUint32(buf[off:off+4], uint32(val))
	}
}

func inPlaceIATRange(img *pe.Image, runs []importRun, ptrSize uint32) (uint32, uint32, bool) {
	var minRVA, maxEnd uint32
	commonSec := -2
	for _, r := range runs {
		if !r.inPlace || len(r.slotRVAs) == 0 {
			continue
		}
		sec := img.SectionOfRVA(r.firstThunk)
		if commonSec == -2 {
			commonSec = sec
		} else if sec != commonSec {
			// Spans multiple sections: pick the first section's run range rather than spanning across sections.
			continue
		}
		start := r.slotRVAs[0]
		end := r.slotRVAs[len(r.slotRVAs)-1] + 2*ptrSize // include null terminator slot
		if minRVA == 0 || start < minRVA {
			minRVA = start
		}
		if end > maxEnd {
			maxEnd = end
		}
	}
	if minRVA == 0 || maxEnd <= minRVA {
		return 0, 0, false
	}
	return minRVA, maxEnd, true
}

// applyInPlaceThunks writes disk-image INT/HintName/Ordinal values into each in-place
// DirectSlot RVA, ensures each run ends with a zero terminator word (when safe), and
// marks containing sections writable so the PE loader can always bind in-place IAT slots.
func applyInPlaceThunks(img *pe.Image, ptrSize uint32, runs []importRun, thunks map[uint32]uint64) {
	occupied := make(map[uint32]bool, len(thunks))
	for rva := range thunks {
		occupied[rva] = true
	}

	for _, run := range runs {
		if !run.inPlace || len(run.slotRVAs) == 0 {
			continue
		}
		for _, slotRVA := range run.slotRVAs {
			val := thunks[slotRVA]
			va := img.ImageBase + uint64(slotRVA)
			if img.Is64 {
				img.WriteU64(va, val)
			} else {
				img.WriteU32(va, uint32(val))
			}
			if secIdx := img.SectionOfRVA(slotRVA); secIdx >= 0 {
				img.Sections[secIdx].Characteristics |= pe.SCN_MEM_WRITE
			}
		}

		// Ensure the slot immediately after the last DirectSlot in this run is null-terminated
		// (only if that RVA is not itself another DirectSlot and lies in the same section).
		termRVA := run.slotRVAs[len(run.slotRVAs)-1] + ptrSize
		if !occupied[termRVA] && img.SectionOfRVA(termRVA) == img.SectionOfRVA(run.firstThunk) {
			termVA := img.ImageBase + uint64(termRVA)
			if img.Is64 {
				img.WriteU64(termVA, 0)
			} else {
				img.WriteU32(termVA, 0)
			}
		}
	}
}

func needsTrampoline(is64 bool, s ResolvedSite) bool {
	if s.SiteLen < 6 {
		if s.Kind == SiteCall || s.Kind == SiteJmp {
			return true
		}
		// On x86, 5-byte `MOV EAX, [va32]` fits in `A1 <va32>` without a trampoline.
		if !is64 && s.Kind == SiteMov && s.SiteLen == 5 && s.DstReg == x86.RAX {
			return false
		}
	}
	return false
}

// patchResolvedSites rewrites every resolved import thunk site in original executable
// sections back to clean direct IAT instructions and returns the patched site count
// plus any x86 IMAGE_REL_BASED_HIGHLOW relocations required.
func patchResolvedSites(
	img *pe.Image,
	sites []ResolvedSite,
	apiToSlot map[importKey]uint32,
	stubs map[importKey]uint32,
) (int, []pe.RelocFixup, error) {
	var relocs []pe.RelocFixup
	patched := 0

	for _, s := range sites {
		key := makeImportKey(s.API)
		slotRVA, ok := apiToSlot[key]
		if !ok {
			continue
		}

		var patch []byte
		if img.Is64 {
			switch s.Kind {
			case SiteCall, SiteJmp:
				if s.SiteLen >= 6 {
					disp := int32(int64(slotRVA) - int64(s.SiteRVA+6))
					patch = make([]byte, s.SiteLen)
					patch[0] = 0xFF
					if s.Kind == SiteCall {
						patch[1] = 0x15
					} else {
						patch[1] = 0x25
					}
					binary.LittleEndian.PutUint32(patch[2:6], uint32(disp))
					for i := 6; i < int(s.SiteLen); i++ {
						patch[i] = 0x90
					}
				} else if s.SiteLen == 5 {
					stubRVA, hasStub := stubs[key]
					if !hasStub {
						return patched, relocs, fmt.Errorf("iat: missing x64 trampoline stub for 5-byte site at 0x%x", s.SiteRVA)
					}
					disp := int32(int64(stubRVA) - int64(s.SiteRVA+5))
					patch = make([]byte, 5)
					if s.Kind == SiteCall {
						patch[0] = 0xE8
					} else {
						patch[0] = 0xE9
					}
					binary.LittleEndian.PutUint32(patch[1:5], uint32(disp))
				} else {
					return patched, relocs, fmt.Errorf("iat: unsupported x64 site length %d at 0x%x", s.SiteLen, s.SiteRVA)
				}

			case SiteMov:
				if s.SiteLen < 7 {
					return patched, relocs, fmt.Errorf("iat: unsupported x64 MOV site length %d at 0x%x", s.SiteLen, s.SiteRVA)
				}
				dst := s.DstReg & 0x0F
				rex := byte(0x48 | ((dst >> 3) << 2))
				modrm := byte(((dst & 7) << 3) | 5)
				disp := int32(int64(slotRVA) - int64(s.SiteRVA+7))
				patch = make([]byte, s.SiteLen)
				patch[0] = rex
				patch[1] = 0x8B
				patch[2] = modrm
				binary.LittleEndian.PutUint32(patch[3:7], uint32(disp))
				for i := 7; i < int(s.SiteLen); i++ {
					patch[i] = 0x90
				}
			}
		} else {
			// x86 (PE32): absolute 32-bit VA = ImageBase + slotRVA + IMAGE_REL_BASED_HIGHLOW reloc.
			va32 := uint32(img.ImageBase) + slotRVA
			switch s.Kind {
			case SiteCall, SiteJmp:
				if s.SiteLen >= 6 {
					patch = make([]byte, s.SiteLen)
					patch[0] = 0xFF
					if s.Kind == SiteCall {
						patch[1] = 0x15
					} else {
						patch[1] = 0x25
					}
					binary.LittleEndian.PutUint32(patch[2:6], va32)
					for i := 6; i < int(s.SiteLen); i++ {
						patch[i] = 0x90
					}
					relocs = append(relocs, pe.RelocFixup{
						RVA:  s.SiteRVA + 2,
						Type: relocTypeHighLow,
					})
				} else if s.SiteLen == 5 {
					stubRVA, hasStub := stubs[key]
					if !hasStub {
						return patched, relocs, fmt.Errorf("iat: missing x86 trampoline stub for 5-byte site at 0x%x", s.SiteRVA)
					}
					disp := int32(int64(stubRVA) - int64(s.SiteRVA+5))
					patch = make([]byte, 5)
					if s.Kind == SiteCall {
						patch[0] = 0xE8
					} else {
						patch[0] = 0xE9
					}
					binary.LittleEndian.PutUint32(patch[1:5], uint32(disp))
				} else {
					return patched, relocs, fmt.Errorf("iat: unsupported x86 site length %d at 0x%x", s.SiteLen, s.SiteRVA)
				}

			case SiteMov:
				dst := s.DstReg & 0x07
				if s.SiteLen == 5 && dst == x86.RAX {
					patch = make([]byte, 5)
					patch[0] = 0xA1
					binary.LittleEndian.PutUint32(patch[1:5], va32)
					relocs = append(relocs, pe.RelocFixup{
						RVA:  s.SiteRVA + 1,
						Type: relocTypeHighLow,
					})
				} else if s.SiteLen >= 6 {
					patch = make([]byte, s.SiteLen)
					patch[0] = 0x8B
					patch[1] = byte((dst << 3) | 5)
					binary.LittleEndian.PutUint32(patch[2:6], va32)
					for i := 6; i < int(s.SiteLen); i++ {
						patch[i] = 0x90
					}
					relocs = append(relocs, pe.RelocFixup{
						RVA:  s.SiteRVA + 2,
						Type: relocTypeHighLow,
					})
				} else {
					return patched, relocs, fmt.Errorf("iat: unsupported x86 MOV site length %d (reg=%d) at 0x%x", s.SiteLen, s.DstReg, s.SiteRVA)
				}
			}
		}

		if len(patch) == 0 {
			continue
		}
		if !img.WriteBytesRVA(s.SiteRVA, patch) {
			return patched, relocs, fmt.Errorf("iat: failed writing %d-byte patch at RVA 0x%x", len(patch), s.SiteRVA)
		}
		patched++
	}

	return patched, relocs, nil
}

// canStripVMPSections performs a conservative safety check after IAT patching:
// returns true iff:
//  1. There are VMP sections to strip,
//  2. The recovered OEP does NOT reside in a VMP section,
//  3. Essential non-import directories (Resources/Exception/TLS/LoadConfig/BaseReloc)
//     do not live inside a VMP section (unless empty),
//  4. No remaining valid CALL/JMP (`E8`/`E9`) instruction decoded along real code paths
//     in original executable sections targets a VMP section (which would indicate
//     un-devirtualized virtualized/mutated functions still living in `.vmp0`).
func canStripVMPSections(img *pe.Image, vmpInfo pe.VMPSectionInfo, vmpIdxSet map[int]bool, oep uint32) bool {
	if len(vmpInfo.VMPIndices) == 0 {
		return false
	}

	// If OEP itself is still inside a VMP section (or unresolved), never strip.
	if oep == 0 {
		return false
	}
	oepSec := img.SectionOfRVA(oep)
	if oepSec < 0 || vmpIdxSet[oepSec] {
		return false
	}

	// Check critical preserved data directories — if ResourceProtection or TLS relocated
	// them inside a VMP section, be conservative only when stripping would break runtime.
	// Note: VMP 3.12 Pack moves `.pdata` (DirException), `.tls` (DirTLS), and `.loadconfig`
	// (DirLoadConfig) into `.vmp2`/`.vmp3` on Go/Rust binaries even when ZERO functions are
	// virtualized/mutated (e.g. samples 03, 05, 10). `pe.Image.Serialize` cleanly clears
	// any DataDirectory pointing into a stripped section, so only check `DirResource` if
	// it resides in a VMP section (not `.rsrc`).
	if dd := img.DataDirs[pe.DirResource]; dd.RVA != 0 && dd.Size != 0 {
		if sec := img.SectionOfRVA(dd.RVA); sec >= 0 && vmpIdxSet[sec] {
			return false
		}
	}

	memLen := uint32(len(img.Mem))
	vmpRanges := make([]addrRange, 0, len(vmpInfo.VMPIndices))
	for _, idx := range vmpInfo.VMPIndices {
		if idx < 0 || idx >= len(img.Sections) {
			continue
		}
		sec := img.Sections[idx]
		end := sectionRVAEnd(sec, memLen)
		if end > sec.VirtualAddress {
			vmpRanges = append(vmpRanges, addrRange{start: sec.VirtualAddress, end: end})
		}
	}
	if len(vmpRanges) == 0 {
		return false
	}

	// Collect original executable sections.
	origExec := make([]int, 0, len(img.Sections))
	for idx, sec := range img.Sections {
		if vmpIdxSet[idx] {
			continue
		}
		// Skip newly added `.vmpiat` section.
		if strings.EqualFold(strings.TrimRight(sec.Name, "\x00"), ".vmpiat") {
			continue
		}
		if isOrigCodeSection(sec) {
			origExec = append(origExec, idx)
		}
	}

	// Conservative scan of original executable sections for remaining E8/E9 -> VMP stubs.
	// Distinguishes genuine VMP stubs (which occur at valid instruction boundaries / function
	// prologues, or target valid non-zero code inside a VMP code section) from random
	// immediate/data bytes inside large Go/Rust `.text` rodata/pclntab tables:
	//  - Check linear disassembly from section start AND reachable CFG from OEP + `.pdata`
	//    function entries + aligned 16-byte function entry candidates (`E9 rel32` / `E8 rel32`).
	//  - Additionally, for any raw `E8`/`E9` targeting a VMP executable section, require that
	//    it appears at a valid decoded instruction boundary (via CFG/entry scan) OR that the
	//    previous instruction boundary aligns cleanly and the target bytes in VMP are valid
	//    executable VMP stub code (e.g. `68 <imm32> E9` / `E9` / `push`/`sub`/`call`).
	if hasReachableVMPBranch(img, origExec, vmpRanges, vmpIdxSet, oep) {
		return false
	}
	if hasPrologueVMPJump(img, origExec, vmpRanges, vmpIdxSet) {
		return false
	}

	return true
}

// hasReachableVMPBranch performs a fast CFG walk from OEP (and x64 .pdata function entries
// if present) across original executable sections, returning true if any reachable decoded
// CALL/JMP targets a VMP section.
func hasReachableVMPBranch(
	img *pe.Image,
	origExec []int,
	vmpRanges []addrRange,
	vmpIdxSet map[int]bool,
	oep uint32,
) bool {
	execRanges := make([]addrRange, 0, len(origExec))
	memLen := uint32(len(img.Mem))
	for _, idx := range origExec {
		sec := img.Sections[idx]
		end := sectionRVAEnd(sec, memLen)
		if end > sec.VirtualAddress {
			execRanges = append(execRanges, addrRange{start: sec.VirtualAddress, end: end})
		}
	}
	if len(execRanges) == 0 {
		return false
	}

	visited := make(map[uint32]bool, 1024)
	queue := make([]uint32, 0, 256)
	enqueue := func(rva uint32) {
		if inRanges(rva, execRanges) && !visited[rva] {
			visited[rva] = true
			queue = append(queue, rva)
		}
	}

	enqueue(oep)

	// Also seed from x64 `.pdata` (Exception Directory) RUNTIME_FUNCTION.BeginAddress entries.
	if img.Is64 {
		dd := img.DataDirs[pe.DirException]
		if dd.RVA != 0 && dd.Size >= 12 {
			if pdata, ok := img.ReadBytesRVA(dd.RVA, dd.Size); ok {
				for off := 0; off+12 <= len(pdata); off += 12 {
					beginRVA := binary.LittleEndian.Uint32(pdata[off : off+4])
					if beginRVA != 0 {
						enqueue(beginRVA)
					}
				}
			}
		}
	}

	// Also seed every section start in origExec (catches NASM/MASM/C functions placed before OEP).
	for _, r := range execRanges {
		enqueue(r.start)
	}

	const maxVisitedInsns = 250_000
	decodedCount := 0

	for len(queue) > 0 && decodedCount < maxVisitedInsns {
		rva := queue[0]
		queue = queue[1:]

		for decodedCount < maxVisitedInsns {
			if !inRanges(rva, execRanges) {
				break
			}
			rem := memLen - rva
			if rem == 0 {
				break
			}
			n := uint32(15)
			if rem < n {
				n = rem
			}
			ins := x86.Decode(img.Mem[rva:rva+n], img.Is64)
			if ins.Op == x86.OpInvalid || ins.Len == 0 {
				break
			}
			decodedCount++
			nextRVA := rva + uint32(ins.Len)

			switch ins.Op {
			case x86.OpCALL, x86.OpJMP, x86.OpJCC, x86.OpLOOP, x86.OpLOOPE, x86.OpLOOPNE, x86.OpJRCXZ:
				if ins.NumOps > 0 && ins.Ops[0].Kind == x86.OperRel {
					targetVA := int64(img.ImageBase+uint64(nextRVA)) + ins.Ops[0].Disp
					if targetVA >= int64(img.ImageBase) {
						targetRVA := uint32(uint64(targetVA) - img.ImageBase)
						if inRanges(targetRVA, vmpRanges) {
							return true
						}
						if inRanges(targetRVA, execRanges) {
							enqueue(targetRVA)
						}
					}
				}
				if ins.Op == x86.OpJMP {
					// Unconditional jump terminates straight-line fallthrough.
					rva = 0
					break
				}
				rva = nextRVA

			case x86.OpRET, x86.OpINT3, x86.OpUD2:
				// Straight-line block ends; also probe next 16-byte aligned boundary in small code sections
				// for adjacent functions (e.g., NASM functions placed between 0x1000 and OEP).
				aligned := alignUp32(nextRVA, 16)
				if aligned != nextRVA && inRanges(aligned, execRanges) && img.Mem[aligned] != 0x00 && img.Mem[aligned] != 0xCC {
					enqueue(aligned)
				}
				rva = 0

			default:
				rva = nextRVA
			}

			if rva == 0 || visited[rva] {
				break
			}
			visited[rva] = true
		}
	}

	return false
}

// hasPrologueVMPJump checks aligned 16-byte function entry boundaries in original
// executable sections for VMP virtualization/mutation/ultra stubs targeting an executable
// VMP section. Recognizes direct `E8`/`E9 rel32`, `68 imm32; E8/E9 rel32`, and Ultra/VM
// mutated prologues (e.g. `push reg; pushf; mov reg, imm; ...; E8/E9 rel32`) by decoding
// up to 8 instructions from each aligned function prologue preceded by padding/RET.
func hasPrologueVMPJump(
	img *pe.Image,
	origExec []int,
	vmpRanges []addrRange,
	vmpIdxSet map[int]bool,
) bool {
	memLen := uint32(len(img.Mem))
	for _, idx := range origExec {
		sec := img.Sections[idx]
		start := sec.VirtualAddress
		end := sectionRVAEnd(sec, memLen)
		if end <= start+5 {
			continue
		}
		code := img.Mem[start:end]
		for off := uint32(0); off+5 <= uint32(len(code)); off += 16 {
			// Require start of section OR preceded by function-boundary padding/RET (`CC`/`90`/`C3`/`00`).
			if off != 0 && !isPaddingOrRet(code[off-1]) {
				continue
			}
			// Decode up to 8 straight-line instructions from this aligned function prologue
			// looking for a relative CALL/JMP targeting an executable VMP section.
			cur := start + off
			for step := 0; step < 8 && cur < end; step++ {
				if img.Mem[cur] == 0x00 || img.Mem[cur] == 0xCC {
					break
				}
				rem := end - cur
				n := uint32(15)
				if rem < n {
					n = rem
				}
				ins := x86.Decode(img.Mem[cur:cur+n], img.Is64)
				if ins.Op == x86.OpInvalid || ins.Len == 0 {
					break
				}
				nextRVA := cur + uint32(ins.Len)
				if (ins.Op == x86.OpCALL || ins.Op == x86.OpJMP) && ins.NumOps > 0 && ins.Ops[0].Kind == x86.OperRel {
					targetVA := int64(img.ImageBase+uint64(nextRVA)) + ins.Ops[0].Disp
					if targetVA >= int64(img.ImageBase) {
						targetRVA := uint32(uint64(targetVA) - img.ImageBase)
						if inRanges(targetRVA, vmpRanges) {
							targetSec := img.SectionOfRVA(targetRVA)
							if targetSec >= 0 && vmpIdxSet[targetSec] && (img.Sections[targetSec].Characteristics&pe.SCN_MEM_EXECUTE) != 0 {
								// Confirm target decodes as a valid non-zero instruction.
								if targetRVA < memLen && img.Mem[targetRVA] != 0x00 {
									tn := uint32(15)
									if memLen-targetRVA < tn {
										tn = memLen - targetRVA
									}
									if tins := x86.Decode(img.Mem[targetRVA:targetRVA+tn], img.Is64); tins.Op != x86.OpInvalid && tins.Len > 0 {
										return true
									}
								}
							}
						}
					}
					if ins.Op == x86.OpJMP {
						break
					}
				}
				if ins.Op == x86.OpRET || ins.Op == x86.OpINT3 || ins.Op == x86.OpUD2 {
					break
				}
				cur = nextRVA
			}
		}
	}
	return false
}

func isPaddingOrRet(b byte) bool {
	return b == 0xCC || b == 0x90 || b == 0xC3 || b == 0x00
}

func makeIndexSet(indices []int) map[int]bool {
	m := make(map[int]bool, len(indices))
	for _, idx := range indices {
		m[idx] = true
	}
	return m
}

func countDistinctDLLs(entries []pe.ImportEntry) int {
	seen := make(map[string]bool)
	for _, e := range entries {
		dl := strings.ToLower(strings.TrimSpace(e.DLL))
		if dl != "" {
			seen[dl] = true
		}
	}
	return len(seen)
}
