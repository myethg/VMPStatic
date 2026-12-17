package x86

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/binary"
	"fmt"
	"io"
	"sort"
	"strings"
	"sync"
	"unicode/utf16"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/ulikunitz/xz/lzma"
)

//go:embed winexports.txt.gz
var embeddedWinExportsGz []byte

var (
	winExportsOnce sync.Once
	winExportsDB   map[string][]string
)

func getWinExportsDB() map[string][]string {
	winExportsOnce.Do(func() {
		winExportsDB = make(map[string][]string, 64)
		zr, err := gzip.NewReader(bytes.NewReader(embeddedWinExportsGz))
		if err != nil {
			return
		}
		defer zr.Close()
		raw, err := io.ReadAll(zr)
		if err != nil {
			return
		}
		var curDLL string
		for _, line := range strings.Split(string(raw), "\n") {
			if len(line) == 0 {
				continue
			}
			if line[0] == '@' {
				curDLL = strings.ToLower(line[1:])
				continue
			}
			if curDLL != "" {
				winExportsDB[curDLL] = append(winExportsDB[curDLL], line)
			}
		}
	})
	return winExportsDB
}

type ResolvedAPI struct {
	DLL       string
	Name      string
	Ordinal   uint16
	ByOrdinal bool
	StubVA    uint64
}

type synthDLL struct {
	name      string // canonical lowercase dll name (e.g. "kernel32.dll")
	origName  string
	base      uint64
	size      uint64
	mem       []byte
	exports   []string
	nameToVA  map[string]uint64
	nextDynID uint32
	ldrEntry  uint64
}

type WinEnv struct {
	CPU        *CPU
	Image      *pe.Image
	HeapCursor uint64
	OEP        uint32 // recovered OEP RVA when execution leaves VMP section into original code!
	ReachedOEP bool
	StubToAPI  map[uint64]ResolvedAPI // synthetic API stub VA -> DLL!API
	APIToStub  map[string]uint64      // "kernel32.dll!VirtualAlloc" (lowercased dll) -> StubVA
	// Tracked writes during EP loader execution:
	WrittenSlots map[uint32]uint64 // RVA inside image written with a pointer-like value (or encrypted slot)
	UnpackedSecs map[int]bool      // section indices written during EP execution

	// Optional live progress callback invoked periodically during RunToOEP (~every 2M steps).
	OnProgress func(steps uint64, unpackedSecs int, writtenSlots int)

	// Internal synthetic Windows loader state
	vmpInfo     pe.VMPSectionInfo
	heapBase    uint64
	heapEnd     uint64
	tebBase     uint64
	pebBase     uint64
	ldrBase     uint64
	tebMem      []byte
	kuserBase   uint64
	rawFileBase uint64
	rawFileSize uint64
	nextDLLBase uint64
	dllStep     uint64
	dlls        map[string]*synthDLL // lowercased dll name -> synthDLL
	dllByBase   map[uint64]*synthDLL
	dllOrder    []*synthDLL
	zwSorted    []string          // sorted Zw* exports in ntdll (index == SSN!)
	handleKind  map[uint64]string // "ntdll" or "exe"
	nextHandle  uint64
	ldrCount    int
	ldrStrCur   int
	abortErr    error
	stopNow     bool
	secRanges   []secRange
	vmpSecMask  []bool
	origExecSec []bool
	// Precomputed fast-range bounds for O(1) OEP check & write tracking
	origExecLoVA uint64
	origExecHiVA uint64
	singleOrigEx bool
	secTouched   []bool
	hasVMPSecs   bool
	vmpLoVA      uint64
	vmpHiVA      uint64
	imgEnd       uint64

	// Native LZMA fast-path acceleration (intercepts VMP's LzmaDecode call right after HeapAlloc(probs))
	lzmaProbsVA  uint64
	lzmaLastIn   uint64
	lzmaLastOut  uint64
	lzmaActive   bool
	threadHidden bool

	// Lightweight TLS/FLS slots for CRT initialization stubs (e.g. VMProtectSDK / ResourceProtection runtime)
	tlsValues map[uint32]uint64
	nextTLS   uint32
	lastError uint32
	sehCtxVA  uint64
}

type secRange struct {
	start uint32
	end   uint32
	idx   int
}

// NewWinEnv constructs a pure-Go static synthetic Windows loader environment
// (PEB/TEB/LDR, ntdll/kernel32/kernelbase + on-demand DLLs, raw-file view for MemoryProtection)
// ready to run VMP's EP loader to OEP for both PE32+ (x64) and PE32 (x86).
func NewWinEnv(img *pe.Image) *WinEnv {
	cpu := NewCPU(img, true) // clone img.Mem so WinEnv executes cleanly without mutating input directly
	w := &WinEnv{
		CPU:          cpu,
		Image:        img,
		StubToAPI:    make(map[uint64]ResolvedAPI, 4096),
		APIToStub:    make(map[string]uint64, 4096),
		WrittenSlots: make(map[uint32]uint64, 512),
		UnpackedSecs: make(map[int]bool, 16),
		dlls:         make(map[string]*synthDLL, 32),
		dllByBase:    make(map[uint64]*synthDLL, 32),
		handleKind:   make(map[uint64]string, 16),
		nextHandle:   0x1001,
		tlsValues:    make(map[uint32]uint64, 16),
		nextTLS:      1,
	}

	if img == nil {
		return w
	}

	w.vmpInfo = img.ClassifyVMP()
	w.imgEnd = img.ImageBase + uint64(len(cpu.ImgMem))

	// Build section classification lookup tables for fast O(1)/tiny-loop OEP & write checks.
	numSecs := len(img.Sections)
	w.vmpSecMask = make([]bool, numSecs)
	for _, idx := range w.vmpInfo.VMPIndices {
		if idx >= 0 && idx < numSecs {
			w.vmpSecMask[idx] = true
		}
	}
	w.origExecSec = make([]bool, numSecs)
	for i := range img.Sections {
		s := &img.Sections[i]
		vsz := s.VirtualSize
		if s.SizeOfRawData > vsz {
			vsz = s.SizeOfRawData
		}
		if vsz == 0 {
			vsz = img.SectionAlign
			if vsz == 0 {
				vsz = 0x1000
			}
		}
		vszAligned := alignUpU32(vsz, img.SectionAlign)
		w.secRanges = append(w.secRanges, secRange{
			start: s.VirtualAddress,
			end:   s.VirtualAddress + vszAligned,
			idx:   i,
		})
		if !w.vmpSecMask[i] {
			if (s.Characteristics&(pe.SCN_MEM_EXECUTE|pe.SCN_CNT_CODE)) != 0 ||
				strings.EqualFold(s.Name, ".text") ||
				strings.EqualFold(s.Name, "CODE") ||
				strings.EqualFold(s.Name, ".code") {
				w.origExecSec[i] = true
			}
		}
	}
	// Fallback: if no non-VMP section was marked executable, mark section 0 if non-VMP.
	hasOrigExec := false
	for _, ok := range w.origExecSec {
		if ok {
			hasOrigExec = true
			break
		}
	}
	if !hasOrigExec && numSecs > 0 && !w.vmpSecMask[0] {
		w.origExecSec[0] = true
	}
	w.secTouched = make([]bool, numSecs)
	origExecCount := 0
	for i := range w.secRanges {
		sr := &w.secRanges[i]
		if w.origExecSec[sr.idx] {
			origExecCount++
			lo := img.ImageBase + uint64(sr.start)
			hi := img.ImageBase + uint64(sr.end)
			if w.origExecLoVA == 0 || lo < w.origExecLoVA {
				w.origExecLoVA = lo
			}
			if hi > w.origExecHiVA {
				w.origExecHiVA = hi
			}
		}
	}
	w.singleOrigEx = origExecCount == 1

	// Choose non-overlapping synthetic address layout for x64 vs x86.
	if img.Is64 {
		w.heapBase = 0x00000000_50000000
		w.tebBase = 0x00000000_60000000
		w.rawFileBase = 0x00000000_30000000
		w.nextDLLBase = 0x00007FF0_00000000
		w.dllStep = 0x00000000_01000000
		w.kuserBase = 0x00000000_7FFE0000
		// Guard against low ImageBase (e.g. Go x64 at 0x400000) or colliding ImageBase
		if w.overlapsImg(w.heapBase, 0x08000000) {
			w.heapBase = 0x00000100_50000000
		}
		if w.overlapsImg(w.tebBase, 0x00040000) {
			w.tebBase = 0x00000100_60000000
		}
		if w.overlapsImg(w.rawFileBase, uint64(len(img.Raw))+0x10000) {
			w.rawFileBase = 0x00000100_30000000
		}
	} else {
		w.heapBase = 0x20000000
		w.tebBase = 0x60000000
		w.rawFileBase = 0x30000000
		w.nextDLLBase = 0x70000000
		w.dllStep = 0x00400000
		w.kuserBase = 0x7FFE0000
	}

	// Configure WinEnv's dedicated fast single-threaded DecodeCache (~3.1 MB fixed!)
	// and a 1 MB stack + 16 MB heap (keeping total WinEnv RAM tiny even on 12 MB PEs).
	const envStackSize = 0x100000 // 1 MB
	cpu.StackMem = make([]byte, envStackSize)
	cpu.Regs[RSP] = cpu.StackBase + envStackSize - 0x20000
	cpu.Cache = newFastDecodeCache(cpu.ImgBase, cpu.Is64, cpu.ImgMem)

	// Map Heap (16 MB — plenty for VMP loader + LZMA allocations while staying lean on RAM).
	// Reserve the first 4 KB page at w.heapBase as a clean synthetic Windows _HEAP header
	// (Flags = HEAP_GROWABLE (2), ForceFlags = 0 at XP/Win7/Win10 x86 & x64 offsets)
	// so VMP's CheckDebugger ProcessHeap.Flags/ForceFlags inspection passes cleanly and
	// HeapAlloc allocations starting at w.heapBase+0x1000 never overwrite the _HEAP header!
	const heapSize = uint64(0x01000000) // 16 MB
	heapMem := make([]byte, heapSize)
	if img.Is64 {
		binary.LittleEndian.PutUint32(heapMem[0x14:], 2) // XP x64 Flags
		binary.LittleEndian.PutUint32(heapMem[0x70:], 2) // Vista/Win7/Win10 x64 Flags = HEAP_GROWABLE
		binary.LittleEndian.PutUint32(heapMem[0x74:], 0) // ForceFlags = 0
	} else {
		binary.LittleEndian.PutUint32(heapMem[0x0C:], 2) // XP x86 Flags
		binary.LittleEndian.PutUint32(heapMem[0x40:], 2) // Vista/Win7/Win10 x86 Flags = HEAP_GROWABLE
		binary.LittleEndian.PutUint32(heapMem[0x44:], 0) // ForceFlags = 0
	}
	w.HeapCursor = w.heapBase + 0x1000
	w.heapEnd = w.heapBase + heapSize
	cpu.AddRegion(w.heapBase, heapMem, false)

	// Map KUSER_SHARED_DATA (0x7FFE0000) with plausible NT 10.0 fields
	kuser := make([]byte, 0x2000)
	binary.LittleEndian.PutUint32(kuser[0x26C:], 10)    // NtMajorVersion
	binary.LittleEndian.PutUint32(kuser[0x270:], 0)     // NtMinorVersion
	binary.LittleEndian.PutUint32(kuser[0x260:], 19045) // NtBuildNumber
	binary.LittleEndian.PutUint32(kuser[0x004:], 0x0FA00000)
	cpu.AddRegion(w.kuserBase, kuser, false)

	// Map untouched raw file bytes for MemoryProtection (ZwOpenFile -> ZwCreateSection -> ZwMapViewOfSection)
	w.rawFileSize = uint64(len(img.Raw))
	rawAligned := (w.rawFileSize + 0xFFF) &^ 0xFFF
	if rawAligned == 0 {
		rawAligned = 0x1000
	}
	rawBuf := make([]byte, rawAligned)
	copy(rawBuf, img.Raw)
	cpu.AddRegion(w.rawFileBase, rawBuf, true)

	// Map TEB / PEB / LDR region (256 KB to comfortably hold many on-demand LDR entries + UTF-16 names)
	w.tebMem = make([]byte, 0x40000)
	w.pebBase = w.tebBase + 0x2000
	w.ldrBase = w.tebBase + 0x3000
	w.ldrStrCur = 0x10000
	cpu.AddRegion(w.tebBase, w.tebMem, false)
	if img.Is64 {
		cpu.GSBase = w.tebBase
	} else {
		cpu.FSBase = w.tebBase
	}

	// Collect all imports declared in the outer PE so every referenced DLL + API is guaranteed present!
	imports := img.Imports
	if len(imports) == 0 {
		imports = img.ParseImports()
	}
	extraPerDLL := make(map[string][]string)
	origDLLNames := make(map[string]string)
	var dllInitOrder []string
	seenDLL := make(map[string]bool)
	addInitDLL := func(name string) {
		low := normalizeDLLName(name)
		if !seenDLL[low] {
			seenDLL[low] = true
			origDLLNames[low] = name
			dllInitOrder = append(dllInitOrder, low)
		}
	}
	// Core system DLLs ALWAYS come first (ntdll, kernel32, kernelbase)
	addInitDLL("ntdll.dll")
	addInitDLL("kernel32.dll")
	addInitDLL("kernelbase.dll")

	for _, imp := range imports {
		low := normalizeDLLName(imp.DLL)
		addInitDLL(imp.DLL)
		if !imp.ByOrdinal && imp.Name != "" {
			extraPerDLL[low] = append(extraPerDLL[low], imp.Name)
		}
	}

	// Materialize initial synthetic DLLs
	for _, low := range dllInitOrder {
		w.ensureDLL(origDLLNames[low], extraPerDLL[low])
	}

	// Build initial TEB/PEB/LDR structures + link main EXE and all loaded synthetic DLLs
	w.initTEBPEBLDR()

	// Pre-populate outer PE IAT with synthetic API stub addresses!
	for _, imp := range imports {
		if imp.IATRVA == 0 {
			continue
		}
		var stubVA uint64
		if imp.ByOrdinal {
			stubVA = w.resolveOrSynthesizeOrdinal(imp.DLL, imp.Ordinal)
		} else {
			stubVA = w.resolveOrSynthesizeAPI(imp.DLL, imp.Name)
		}
		if stubVA == 0 {
			continue
		}
		va := img.ImageBase + uint64(imp.IATRVA)
		if img.Is64 {
			cpu.WriteMem(va, 8, stubVA)
		} else {
			cpu.WriteMem(va, 4, stubVA)
		}
	}

	// Install fast hooks for external API calls, syscalls, OEP transition, and memory write tracking.
	w.installHooks()

	return w
}

func alignUpU32(v, align uint32) uint32 {
	if align == 0 {
		align = 0x1000
	}
	return (v + align - 1) &^ (align - 1)
}

func (w *WinEnv) overlapsImg(base, size uint64) bool {
	return base < w.imgEnd && base+size > w.Image.ImageBase
}

func (w *WinEnv) overlapsAny(base, size uint64) bool {
	if w.overlapsImg(base, size) {
		return true
	}
	if base < w.CPU.StackBase+uint64(len(w.CPU.StackMem)) && base+size > w.CPU.StackBase {
		return true
	}
	for _, r := range w.CPU.Extra {
		if base < r.Base+uint64(len(r.Data)) && base+size > r.Base {
			return true
		}
	}
	return false
}

func (w *WinEnv) virtualAllocAt(reqBase, size uint64) uint64 {
	aligned := (size + 0xFFF) &^ 0xFFF
	if aligned == 0 {
		aligned = 0x1000
	}
	if reqBase != 0 && reqBase >= 0x10000 {
		reqPage := reqBase &^ 0xFFFF
		if !w.overlapsAny(reqPage, aligned) && aligned <= 0x400000 {
			buf := make([]byte, aligned)
			w.CPU.AddRegion(reqPage, buf, false)
			return reqPage
		}
	}
	return w.virtualAlloc(aligned)
}

func normalizeDLLName(name string) string {
	s := strings.TrimSpace(name)
	// Strip any leading path component (e.g. C:\Windows\System32\foo.dll)
	if idx := strings.LastIndexAny(s, `\/`); idx >= 0 {
		s = s[idx+1:]
	}
	low := strings.ToLower(s)
	if low != "" && !strings.Contains(low, ".") {
		low += ".dll"
	}
	return low
}

// ensureDLL returns the synthetic DLL for name, creating and mapping a valid in-memory PE32/PE32+
// image with Export Directory + deterministic C3 stub VAs on demand if not yet loaded.
func (w *WinEnv) ensureDLL(name string, extraExports []string) *synthDLL {
	low := normalizeDLLName(name)
	if low == "" {
		return nil
	}
	if d, ok := w.dlls[low]; ok {
		return d
	}

	// Gather export names from embedded standard Windows DB + extraExports.
	// CRITICAL PERFORMANCE OPTIMIZATION FOR ntdll.dll:
	// VMP 3.12's Phase 2 loader walks ntdll.dll's AddressOfNames linearly inside VM bytecode to build its
	// direct-syscall SSN table (~600K native x86 steps per Zw* entry!). Including only the exact core Zw*
	// syscalls (plus any Nt*/Rtl* explicitly imported by the outer PE) slashes Phase 2 by 10x+ while
	// preserving 100% accuracy (GetProcAddress/LdrGetProcedureAddress still synthesize any other export on demand!).
	db := getWinExportsDB()
	var baseExports []string
	// Stub body (8 bytes): never executed directly (intercepted at stubVA via StubToAPI).
	// On x64, VMP's MemoryProtection/ResourceProtection HookManager checks whether
	// NtProtectVirtualMemory/LdrFindResource_U/LdrAccessResource etc. exist in ntdll; keeping
	// ntdll exports focused on Zw*/LdrLoadDll/Rtl* avoids x64 inline-hook relocations while still
	// resolving all APIs via GetProcAddress/LdrGetProcedureAddress on demand.
	if low == "ntdll.dll" && w.Image.Is64 {
		// Include ALL non-Zw exports from embedded Windows ntdll DB (except NtProtectVirtualMemory
		// & Ldr*Resource* which trigger x64 HookManager inline-hook relocation errors on Memory/ResourceProtection),
		// PLUS the focused ~30 core Zw* syscalls so VMP 3.12's linear Zw* scan stays 10x fast while EVERY
		// Nt*/Rtl*/Etw*/Csr*/Ldr* import (like NtUnloadDriver, RtlLookupFunctionEntry, RtlAdjustPrivilege) resolves!
		skipX64 := map[string]bool{
			"NtProtectVirtualMemory":     true,
			"LdrAccessResource":          true,
			"LdrFindResourceDirectory_U": true,
			"LdrFindResourceEx_U":        true,
			"LdrFindResource_U":          true,
		}
		for _, e := range db["ntdll.dll"] {
			if strings.HasPrefix(e, "Zw") || skipX64[e] {
				continue
			}
			baseExports = append(baseExports, e)
		}
		baseExports = append(baseExports,
			"ZwAllocateVirtualMemory", "ZwClose", "ZwContinue", "ZwCreateDebugObject", "ZwCreateFile",
			"ZwCreateSection", "ZwDelayExecution", "ZwDeviceIoControlFile", "ZwFlushInstructionCache", "ZwFreeVirtualMemory",
			"ZwGetContextThread", "ZwMapViewOfSection", "ZwOpenFile", "ZwOpenSection", "ZwProtectVirtualMemory",
			"ZwQueryInformationFile", "ZwQueryInformationProcess", "ZwQueryInformationThread", "ZwQueryObject",
			"ZwQuerySection", "ZwQuerySystemInformation", "ZwQueryVirtualMemory", "ZwRaiseHardError",
			"ZwReadFile", "ZwSetContextThread", "ZwSetInformationProcess", "ZwSetInformationThread", "ZwTerminateProcess",
			"ZwUnmapViewOfSection", "ZwWriteFile",
		)
	} else if low == "ntdll.dll" {
		for _, e := range db["ntdll.dll"] {
			if strings.HasPrefix(e, "Zw") {
				continue
			}
			baseExports = append(baseExports, e)
		}
		baseExports = append(baseExports,
			"LdrAccessResource", "LdrFindResourceDirectory_U", "LdrFindResourceEx_U", "LdrFindResource_U",
			"ZwAllocateVirtualMemory", "ZwClose", "ZwContinue", "ZwCreateDebugObject", "ZwCreateFile",
			"ZwCreateSection", "ZwDelayExecution", "ZwDeviceIoControlFile", "ZwFlushInstructionCache", "ZwFreeVirtualMemory",
			"ZwGetContextThread", "ZwMapViewOfSection", "ZwOpenFile", "ZwOpenSection", "ZwProtectVirtualMemory",
			"ZwQueryInformationFile", "ZwQueryInformationProcess", "ZwQueryInformationThread", "ZwQueryObject",
			"ZwQuerySection", "ZwQuerySystemInformation", "ZwQueryVirtualMemory", "ZwRaiseHardError",
			"ZwReadFile", "ZwSetContextThread", "ZwSetInformationProcess", "ZwSetInformationThread", "ZwTerminateProcess",
			"ZwUnmapViewOfSection", "ZwWriteFile",
		)
	} else {
		baseExports = db[low]
	}
	expSet := make(map[string]struct{}, len(baseExports)+len(extraExports)+8)
	for _, e := range baseExports {
		expSet[e] = struct{}{}
	}
	for _, e := range extraExports {
		if e != "" {
			expSet[e] = struct{}{}
		}
	}
	// Guarantee critical exports on kernel32/kernelbase/ntdll even if DB were empty
	if low == "kernel32.dll" || low == "kernelbase.dll" {
		for _, req := range []string{
			"ExitProcess", "FreeLibrary", "GetCurrentProcess", "GetCurrentProcessId",
			"GetCurrentThread", "GetCurrentThreadId", "GetLastError", "SetLastError",
			"GetModuleFileNameA", "GetModuleFileNameW", "GetModuleHandleA", "GetModuleHandleW",
			"GetModuleHandleExA", "GetModuleHandleExW", "GetProcAddress", "GetProcessHeap",
			"GetStdHandle", "GetTickCount", "GetTickCount64", "HeapAlloc", "HeapFree",
			"HeapReAlloc", "HeapCreate", "HeapDestroy", "IsDebuggerPresent",
			"CheckRemoteDebuggerPresent", "IsWow64Process", "LoadLibraryA", "LoadLibraryW",
			"LoadLibraryExA", "LoadLibraryExW", "VirtualAlloc", "VirtualFree", "VirtualProtect",
			"VirtualQuery", "WriteFile", "ReadFile", "CloseHandle", "FlushInstructionCache",
			"QueryPerformanceCounter", "QueryPerformanceFrequency", "GetSystemInfo",
			"GetNativeSystemInfo", "GetVersion", "GetVersionExA", "GetVersionExW",
			"TlsAlloc", "TlsFree", "TlsGetValue", "TlsSetValue", "Sleep",
		} {
			expSet[req] = struct{}{}
		}
	}

	exports := make([]string, 0, len(expSet))
	for e := range expSet {
		exports = append(exports, e)
	}
	sort.Strings(exports)

	if low == "ntdll.dll" {
		w.zwSorted = w.zwSorted[:0]
		for _, e := range exports {
			if strings.HasPrefix(e, "Zw") {
				w.zwSorted = append(w.zwSorted, e)
			}
		}
	}

	// Choose non-overlapping base address for this synthetic DLL
	base := w.nextDLLBase
	for !w.Image.Is64 && (base+0x200000 >= 0x7FF00000 || w.overlapsImg(base, 0x200000)) {
		if base+0x200000 >= 0x7FF00000 {
			base = 0x50000000
		} else {
			base += w.dllStep
		}
	}
	w.nextDLLBase = base + w.dllStep

	d := w.buildSynthPE(base, low, name, exports)
	w.dlls[low] = d
	w.dllByBase[base] = d
	w.dllOrder = append(w.dllOrder, d)
	w.CPU.AddRegion(base, d.mem, false)

	// If TEB/PEB/LDR is already initialized, append this newly loaded DLL to LDR lists immediately!
	if w.ldrCount > 0 {
		w.appendLDREntry(d.base, d.size, d.name)
	}
	return d
}

// buildSynthPE builds a clean, valid minimal PE32 or PE32+ image containing an Export Directory
// with alphabetically sorted AddressOfNames (required for binary search by VMP!) and unique stubs.
// To support ordinal-only Windows imports (e.g. SHELL32.dll ordinal 727, WINSPOOL.DRV ordinal 203,
// COMCTL32/OLEAUT32/WS2_32 high ordinals), AddressOfFunctions is sized to at least 1024 slots so
// VMP's inline Export-Directory ordinal lookup (`AddressOfFunctions[ord - Base]`) ALWAYS resolves
// to a unique deterministic StubVA tracked in StubToAPI!
func (w *WinEnv) buildSynthPE(base uint64, lowName, origName string, exports []string) *synthDLL {
	is64 := w.Image.Is64
	n := len(exports)

	// Minimum NumberOfFunctions ensures ordinal imports up to #1024 resolve cleanly directly
	// through the synthetic Export Directory without raising "The ordinal N could not be located".
	// Keep ntdll lean so VMP's Phase 2 ntdll export walk stays blazing fast.
	minFuncs := 1024
	if lowName == "ntdll.dll" {
		minFuncs = n
	}
	numFuncs := n
	if numFuncs < minFuncs {
		numFuncs = minFuncs
	}

	// Compute dynamic layout sizes so even large DLLs (2500+ exports like ucrtbase) fit cleanly!
	const (
		expDirRVA = 0x2000
		funcOff   = 0x2100
	)
	funcBytes := uint32((numFuncs + 16) * 4)
	namePtrOff := alignUpU32(funcOff+funcBytes, 0x100)
	namePtrBytes := uint32((n + 16) * 4)
	ordOff := alignUpU32(namePtrOff+namePtrBytes, 0x100)
	ordBytes := uint32((n + 16) * 2)
	strOff := alignUpU32(ordOff+ordBytes, 0x100)

	// Compute total string table bytes
	strBytes := uint32(len(lowName) + 1)
	for _, e := range exports {
		strBytes += uint32(len(e) + 1)
	}
	expEnd := alignUpU32(strOff+strBytes, 0x1000)

	// Stubs live in executable area after Export Directory so VMP never confuses them with forwarder strings!
	// Reserve extra space at end for up to 2048 on-demand synthesized stubs (GetProcAddress / ordinals).
	stubBaseRVA := expEnd
	const stubStride = 8
	const dynReserve = 2048
	totalSize := alignUpU32(stubBaseRVA+uint32(numFuncs+dynReserve)*stubStride, 0x1000)

	buf := make([]byte, totalSize)

	// DOS header
	buf[0] = 'M'
	buf[1] = 'Z'
	binary.LittleEndian.PutUint32(buf[0x3C:], 0x80)

	// NT signature & COFF FileHeader at 0x80
	copy(buf[0x80:], "PE\x00\x00")
	if is64 {
		binary.LittleEndian.PutUint16(buf[0x84:], 0x8664) // Machine AMD64
		binary.LittleEndian.PutUint16(buf[0x86:], 1)      // NumberOfSections
		binary.LittleEndian.PutUint16(buf[0x94:], 0xF0)   // SizeOfOptionalHeader
		binary.LittleEndian.PutUint16(buf[0x96:], 0x2022) // Characteristics (DLL | EXEC | LARGE_ADDR)

		oh := 0x98
		binary.LittleEndian.PutUint16(buf[oh:], 0x020B)            // PE32+
		binary.LittleEndian.PutUint32(buf[oh+16:], stubBaseRVA)    // AddressOfEntryPoint
		binary.LittleEndian.PutUint64(buf[oh+24:], base)           // ImageBase
		binary.LittleEndian.PutUint32(buf[oh+32:], 0x1000)         // SectionAlignment
		binary.LittleEndian.PutUint32(buf[oh+36:], 0x200)          // FileAlignment
		binary.LittleEndian.PutUint32(buf[oh+56:], totalSize)      // SizeOfImage
		binary.LittleEndian.PutUint32(buf[oh+60:], 0x200)          // SizeOfHeaders
		binary.LittleEndian.PutUint32(buf[oh+108:], 16)            // NumberOfRvaAndSizes
		binary.LittleEndian.PutUint32(buf[oh+112:], expDirRVA)     // Export Dir RVA
		binary.LittleEndian.PutUint32(buf[oh+116:], expEnd-expDirRVA) // Export Dir Size (MUST NOT overlap stubs!)

		sh := oh + 0xF0
		copy(buf[sh:], ".text\x00\x00\x00")
		binary.LittleEndian.PutUint32(buf[sh+8:], totalSize-0x1000)  // VirtualSize
		binary.LittleEndian.PutUint32(buf[sh+12:], 0x1000)           // VirtualAddress
		binary.LittleEndian.PutUint32(buf[sh+16:], totalSize-0x1000) // SizeOfRawData
		binary.LittleEndian.PutUint32(buf[sh+20:], 0x1000)           // PointerToRawData
		binary.LittleEndian.PutUint32(buf[sh+36:], 0x60000020)       // CODE | EXEC | READ
	} else {
		binary.LittleEndian.PutUint16(buf[0x84:], 0x014C) // Machine I386
		binary.LittleEndian.PutUint16(buf[0x86:], 1)      // NumberOfSections
		binary.LittleEndian.PutUint16(buf[0x94:], 0xE0)   // SizeOfOptionalHeader
		binary.LittleEndian.PutUint16(buf[0x96:], 0x2102) // Characteristics (DLL | EXEC | 32BIT)

		oh := 0x98
		binary.LittleEndian.PutUint16(buf[oh:], 0x010B)            // PE32
		binary.LittleEndian.PutUint32(buf[oh+16:], stubBaseRVA)    // AddressOfEntryPoint
		binary.LittleEndian.PutUint32(buf[oh+28:], uint32(base))   // ImageBase
		binary.LittleEndian.PutUint32(buf[oh+32:], 0x1000)         // SectionAlignment
		binary.LittleEndian.PutUint32(buf[oh+36:], 0x200)          // FileAlignment
		binary.LittleEndian.PutUint32(buf[oh+56:], totalSize)      // SizeOfImage
		binary.LittleEndian.PutUint32(buf[oh+60:], 0x200)          // SizeOfHeaders
		binary.LittleEndian.PutUint32(buf[oh+92:], 16)             // NumberOfRvaAndSizes
		binary.LittleEndian.PutUint32(buf[oh+96:], expDirRVA)      // Export Dir RVA
		binary.LittleEndian.PutUint32(buf[oh+100:], expEnd-expDirRVA)

		sh := oh + 0xE0
		copy(buf[sh:], ".text\x00\x00\x00")
		binary.LittleEndian.PutUint32(buf[sh+8:], totalSize-0x1000)
		binary.LittleEndian.PutUint32(buf[sh+12:], 0x1000)
		binary.LittleEndian.PutUint32(buf[sh+16:], totalSize-0x1000)
		binary.LittleEndian.PutUint32(buf[sh+20:], 0x1000)
		binary.LittleEndian.PutUint32(buf[sh+36:], 0x60000020)
	}

	// Write DLL name string + IMAGE_EXPORT_DIRECTORY
	strCur := strOff
	dllNameRVA := strCur
	copy(buf[strCur:], lowName)
	strCur += uint32(len(lowName)) + 1

	binary.LittleEndian.PutUint32(buf[expDirRVA+12:], dllNameRVA)       // Name
	binary.LittleEndian.PutUint32(buf[expDirRVA+16:], 1)                // OrdinalBase
	binary.LittleEndian.PutUint32(buf[expDirRVA+20:], uint32(numFuncs)) // NumberOfFunctions
	binary.LittleEndian.PutUint32(buf[expDirRVA+24:], uint32(n))        // NumberOfNames
	binary.LittleEndian.PutUint32(buf[expDirRVA+28:], funcOff)          // AddressOfFunctions
	binary.LittleEndian.PutUint32(buf[expDirRVA+32:], namePtrOff)       // AddressOfNames
	binary.LittleEndian.PutUint32(buf[expDirRVA+36:], ordOff)           // AddressOfNameOrdinals

	// Map named exports at indices [0..n-1] (ordinal = i+1) AND ordinal-only stubs at [n..numFuncs-1]!
	// CRITICAL: For ordinal-only slots we mark ByOrdinal=true and Ordinal=uint16(i+1) so the IAT
	// rebuilder emits a proper ordinal import (e.g., SHELL32.dll!#727) rather than a wrong name!
	// Note: for indices < n, VMP might STILL look up a DLL by ordinal (e.g. WS2_32 #6, OLEAUT32 #12,
	// WINSPOOL #203). Keeping AddressOfNameOrdinals[i] = i preserves alphabetical name lookup,
	// and we ALSO reserve ordinal slots >= n for higher ordinals up to numFuncs.
	nameToVA := make(map[string]uint64, n+16)
	zwIdx := uint32(0)
	for i, ename := range exports {
		stubRVA := stubBaseRVA + uint32(i)*stubStride
		stubVA := base + uint64(stubRVA)

		if is64 {
			copy(buf[stubRVA:], []byte{0x48, 0x89, 0x5C, 0x24, 0x08, 0x90, 0x90, 0xC3})
		} else {
			copy(buf[stubRVA:], []byte{0x8B, 0xFF, 0x55, 0x8B, 0xEC, 0x5D, 0xC3, 0x90})
		}

		binary.LittleEndian.PutUint32(buf[funcOff+uint32(i)*4:], stubRVA)
		binary.LittleEndian.PutUint32(buf[namePtrOff+uint32(i)*4:], strCur)
		binary.LittleEndian.PutUint16(buf[ordOff+uint32(i)*2:], uint16(i))
		copy(buf[strCur:], ename)
		strCur += uint32(len(ename)) + 1

		nameToVA[ename] = stubVA
		api := ResolvedAPI{
			DLL:     lowName,
			Name:    ename,
			Ordinal: uint16(i + 1),
			StubVA:  stubVA,
		}
		w.StubToAPI[stubVA] = api
		w.APIToStub[lowName+"!"+ename] = stubVA
		if lowName == "ntdll.dll" && strings.HasPrefix(ename, "Zw") {
			zwIdx++
		}
	}
	for i := n; i < numFuncs; i++ {
		stubRVA := stubBaseRVA + uint32(i)*stubStride
		stubVA := base + uint64(stubRVA)
		if is64 {
			copy(buf[stubRVA:], []byte{0x48, 0x89, 0x5C, 0x24, 0x08, 0x90, 0x90, 0xC3})
		} else {
			copy(buf[stubRVA:], []byte{0x8B, 0xFF, 0x55, 0x8B, 0xEC, 0x5D, 0xC3, 0x90})
		}
		binary.LittleEndian.PutUint32(buf[funcOff+uint32(i)*4:], stubRVA)
		ord := uint16(i + 1)
		key := fmt.Sprintf("#%d", ord)
		nameToVA[key] = stubVA
		api := ResolvedAPI{
			DLL:       lowName,
			Ordinal:   ord,
			ByOrdinal: true,
			StubVA:    stubVA,
		}
		w.StubToAPI[stubVA] = api
		w.APIToStub[lowName+"!"+key] = stubVA
	}
	_ = zwIdx

	return &synthDLL{
		name:      lowName,
		origName:  origName,
		base:      base,
		size:      uint64(totalSize),
		mem:       buf,
		exports:   exports,
		nameToVA:  nameToVA,
		nextDynID: uint32(numFuncs),
	}
}

// resolveOrSynthesizeAPI returns a deterministic StubVA for (dllName, funcName),
// allocating a fresh synthetic stub on the fly if funcName wasn't in the static export list.
func (w *WinEnv) resolveOrSynthesizeAPI(dllName, funcName string) uint64 {
	d := w.ensureDLL(dllName, nil)
	if d == nil || funcName == "" {
		return 0
	}
	if va, ok := d.nameToVA[funcName]; ok {
		return va
	}
	// Dynamically allocate a stub slot in the reserved tail of this DLL!
	const stubStride = 8
	// Find stubBaseRVA from OptionalHeader.AddressOfEntryPoint
	var stubBaseRVA uint32
	if w.Image.Is64 {
		stubBaseRVA = binary.LittleEndian.Uint32(d.mem[0x98+16:])
	} else {
		stubBaseRVA = binary.LittleEndian.Uint32(d.mem[0x98+16:])
	}
	stubRVA := stubBaseRVA + d.nextDynID*stubStride
	if uint64(stubRVA)+stubStride > uint64(len(d.mem)) {
		return 0
	}
	d.nextDynID++
	d.mem[stubRVA] = 0xC3
	stubVA := d.base + uint64(stubRVA)
	d.nameToVA[funcName] = stubVA
	api := ResolvedAPI{
		DLL:    d.name,
		Name:   funcName,
		StubVA: stubVA,
	}
	w.StubToAPI[stubVA] = api
	w.APIToStub[d.name+"!"+funcName] = stubVA
	return stubVA
}

func (w *WinEnv) resolveOrSynthesizeOrdinal(dllName string, ord uint16) uint64 {
	d := w.ensureDLL(dllName, nil)
	if d == nil {
		return 0
	}
	key := fmt.Sprintf("#%d", ord)
	if va, ok := d.nameToVA[key]; ok {
		return va
	}
	// If ordinal maps into exported functions (1-based)
	if ord >= 1 && int(ord-1) < len(d.exports) {
		ename := d.exports[ord-1]
		if va, ok := d.nameToVA[ename]; ok {
			return va
		}
	}
	const stubStride = 8
	stubBaseRVA := binary.LittleEndian.Uint32(d.mem[0x98+16:])
	stubRVA := stubBaseRVA + d.nextDynID*stubStride
	if uint64(stubRVA)+stubStride > uint64(len(d.mem)) {
		return 0
	}
	d.nextDynID++
	d.mem[stubRVA] = 0xC3
	stubVA := d.base + uint64(stubRVA)
	d.nameToVA[key] = stubVA
	api := ResolvedAPI{
		DLL:       d.name,
		Ordinal:   ord,
		ByOrdinal: true,
		StubVA:    stubVA,
	}
	w.StubToAPI[stubVA] = api
	w.APIToStub[d.name+"!"+key] = stubVA
	return stubVA
}

// initTEBPEBLDR populates clean TEB, PEB (BeingDebugged=0, NtGlobalFlag=0, OSMajorVersion=10),
// and PEB_LDR_DATA circular doubly-linked lists (InLoadOrder / InMemoryOrder / InInitOrder).
func (w *WinEnv) initTEBPEBLDR() {
	mem := w.tebMem
	is64 := w.Image.Is64
	if is64 {
		// TEB64: +0x30 Self, +0x60 ProcessEnvironmentBlock, +0x40 ClientId.UniqueProcess, +0x48 UniqueThread
		binary.LittleEndian.PutUint64(mem[0x08:], w.CPU.StackBase+uint64(len(w.CPU.StackMem))) // StackBase
		binary.LittleEndian.PutUint64(mem[0x10:], w.CPU.StackBase)                              // StackLimit
		binary.LittleEndian.PutUint64(mem[0x30:], w.tebBase)
		binary.LittleEndian.PutUint64(mem[0x40:], 1337)
		binary.LittleEndian.PutUint64(mem[0x48:], 1338)
		binary.LittleEndian.PutUint64(mem[0x60:], w.pebBase)

		// PEB64 at +0x2000:
		// +0x02 BeingDebugged = 0 (clean!)
		// +0x10 ImageBaseAddress
		// +0x18 Ldr
		// +0x30 ProcessHeap
		// +0xBC NtGlobalFlag = 0 (clean!)
		// +0x118 OSMajorVersion = 10, +0x11C OSMinorVersion = 0, +0x120 OSBuildNumber = 19045
		binary.LittleEndian.PutUint64(mem[0x2010:], w.Image.ImageBase)
		binary.LittleEndian.PutUint64(mem[0x2018:], w.ldrBase)
		binary.LittleEndian.PutUint64(mem[0x2030:], w.heapBase)
		binary.LittleEndian.PutUint32(mem[0x2118:], 10)
		binary.LittleEndian.PutUint32(mem[0x211C:], 0)
		binary.LittleEndian.PutUint16(mem[0x2120:], 19045)

		// Initialize empty circular list heads at LDR +0x10, +0x20, +0x30
		for _, off := range []uint64{0x10, 0x20, 0x30} {
			head := w.ldrBase + off
			binary.LittleEndian.PutUint64(mem[0x3000+off:], head)
			binary.LittleEndian.PutUint64(mem[0x3000+off+8:], head)
		}
	} else {
		// TEB32: +0x00 ExceptionList, +0x04 StackBase, +0x08 StackLimit, +0x18 Self, +0x30 PEB
		binary.LittleEndian.PutUint32(mem[0x00:], 0xFFFFFFFF)
		binary.LittleEndian.PutUint32(mem[0x04:], uint32(w.CPU.StackBase+uint64(len(w.CPU.StackMem))))
		binary.LittleEndian.PutUint32(mem[0x08:], uint32(w.CPU.StackBase))
		binary.LittleEndian.PutUint32(mem[0x18:], uint32(w.tebBase))
		binary.LittleEndian.PutUint32(mem[0x20:], 1337)
		binary.LittleEndian.PutUint32(mem[0x24:], 1338)
		binary.LittleEndian.PutUint32(mem[0x30:], uint32(w.pebBase))

		// PEB32 at +0x2000:
		// +0x02 BeingDebugged = 0
		// +0x08 ImageBaseAddress
		// +0x0C Ldr
		// +0x18 ProcessHeap
		// +0x68 NtGlobalFlag = 0
		// +0xA4 OSMajorVersion = 10, +0xA8 OSMinorVersion = 0, +0xAC OSBuildNumber = 19045
		binary.LittleEndian.PutUint32(mem[0x2008:], uint32(w.Image.ImageBase))
		binary.LittleEndian.PutUint32(mem[0x200C:], uint32(w.ldrBase))
		binary.LittleEndian.PutUint32(mem[0x2018:], uint32(w.heapBase))
		binary.LittleEndian.PutUint32(mem[0x20A4:], 10)
		binary.LittleEndian.PutUint32(mem[0x20A8:], 0)
		binary.LittleEndian.PutUint16(mem[0x20AC:], 19045)

		// Initialize empty circular list heads at LDR +0x0C, +0x14, +0x1C (LIST_ENTRY32: Flink=+0, Blink=+4!)
		for _, off := range []uint64{0x0C, 0x14, 0x1C} {
			head := uint32(w.ldrBase + off)
			binary.LittleEndian.PutUint32(mem[0x3000+off:], head)
			binary.LittleEndian.PutUint32(mem[0x3000+off+4:], head)
		}
	}

	// Add main executable first, then all initial synthetic DLLs
	w.appendLDREntry(w.Image.ImageBase, uint64(len(w.CPU.ImgMem)), "target.exe")
	for _, d := range w.dllOrder {
		d.ldrEntry = w.appendLDREntry(d.base, d.size, d.name)
	}
}

func (w *WinEnv) allocUTF16(s string) (uint64, uint16) {
	u16 := utf16.Encode([]rune(s))
	byteLen := len(u16) * 2
	need := byteLen + 2
	if w.ldrStrCur+need > len(w.tebMem) {
		return 0, 0
	}
	off := w.ldrStrCur
	for i, c := range u16 {
		binary.LittleEndian.PutUint16(w.tebMem[off+i*2:], c)
	}
	binary.LittleEndian.PutUint16(w.tebMem[off+byteLen:], 0)
	w.ldrStrCur = (off + need + 3) &^ 3
	return w.tebBase + uint64(off), uint16(byteLen)
}

func (w *WinEnv) appendLDREntry(modBase, modSize uint64, baseName string) uint64 {
	const entryBaseOff = 0x4000
	const entryStride = 0x100
	eo := entryBaseOff + w.ldrCount*entryStride
	if eo+entryStride > 0x10000 {
		return 0
	}
	w.ldrCount++
	eaddr := w.tebBase + uint64(eo)
	mem := w.tebMem

	fullPath := `C:\Windows\System32\` + baseName
	if strings.HasSuffix(strings.ToLower(baseName), ".exe") {
		fullPath = `C:\` + baseName
	}
	fullAddr, fullLen := w.allocUTF16(fullPath)
	baseAddr, baseLen := w.allocUTF16(baseName)

	if w.Image.Is64 {
		// Insert at tail of InLoadOrder (+0x10), InMemoryOrder (+0x20), InInitOrder (+0x30)
		listHeads := [3]uint64{0x10, 0x20, 0x30}
		linkOffs := [3]uint64{0x00, 0x10, 0x20}
		for k := 0; k < 3; k++ {
			headOff := uint64(0x3000) + listHeads[k]
			headVA := w.ldrBase + listHeads[k]
			oldTailVA := binary.LittleEndian.Uint64(mem[headOff+8:])
			nodeVA := eaddr + linkOffs[k]
			nodeOff := uint64(eo) + linkOffs[k]

			// node.Flink = head, node.Blink = oldTail
			binary.LittleEndian.PutUint64(mem[nodeOff:], headVA)
			binary.LittleEndian.PutUint64(mem[nodeOff+8:], oldTailVA)
			// oldTail.Flink = node
			oldTailOff := oldTailVA - w.tebBase
			binary.LittleEndian.PutUint64(mem[oldTailOff:], nodeVA)
			// head.Blink = node
			binary.LittleEndian.PutUint64(mem[headOff+8:], nodeVA)
		}
		// DllBase (+0x30), EntryPoint (+0x38), SizeOfImage (+0x40)
		binary.LittleEndian.PutUint64(mem[eo+0x30:], modBase)
		binary.LittleEndian.PutUint64(mem[eo+0x38:], modBase+0x1000)
		binary.LittleEndian.PutUint32(mem[eo+0x40:], uint32(modSize))
		// FullDllName (+0x48: Len, MaxLen, pad, Buf)
		binary.LittleEndian.PutUint16(mem[eo+0x48:], fullLen)
		binary.LittleEndian.PutUint16(mem[eo+0x4A:], fullLen+2)
		binary.LittleEndian.PutUint64(mem[eo+0x50:], fullAddr)
		// BaseDllName (+0x58)
		binary.LittleEndian.PutUint16(mem[eo+0x58:], baseLen)
		binary.LittleEndian.PutUint16(mem[eo+0x5A:], baseLen+2)
		binary.LittleEndian.PutUint64(mem[eo+0x60:], baseAddr)
	} else {
		listHeads := [3]uint64{0x0C, 0x14, 0x1C}
		linkOffs := [3]uint64{0x00, 0x08, 0x10}
		for k := 0; k < 3; k++ {
			headOff := uint64(0x3000) + listHeads[k]
			headVA := uint32(w.ldrBase + listHeads[k])
			oldTailVA := binary.LittleEndian.Uint32(mem[headOff+4:])
			nodeVA := uint32(eaddr + linkOffs[k])
			nodeOff := uint64(eo) + linkOffs[k]

			binary.LittleEndian.PutUint32(mem[nodeOff:], headVA)
			binary.LittleEndian.PutUint32(mem[nodeOff+4:], oldTailVA)
			oldTailOff := uint64(oldTailVA) - w.tebBase
			binary.LittleEndian.PutUint32(mem[oldTailOff:], nodeVA)
			binary.LittleEndian.PutUint32(mem[headOff+4:], nodeVA)
		}
		// DllBase (+0x18), EntryPoint (+0x1C), SizeOfImage (+0x20)
		binary.LittleEndian.PutUint32(mem[eo+0x18:], uint32(modBase))
		binary.LittleEndian.PutUint32(mem[eo+0x1C:], uint32(modBase+0x1000))
		binary.LittleEndian.PutUint32(mem[eo+0x20:], uint32(modSize))
		// FullDllName (+0x24: Len, MaxLen, Buf)
		binary.LittleEndian.PutUint16(mem[eo+0x24:], fullLen)
		binary.LittleEndian.PutUint16(mem[eo+0x26:], fullLen+2)
		binary.LittleEndian.PutUint32(mem[eo+0x28:], uint32(fullAddr))
		// BaseDllName (+0x2C)
		binary.LittleEndian.PutUint16(mem[eo+0x2C:], baseLen)
		binary.LittleEndian.PutUint16(mem[eo+0x2E:], baseLen+2)
		binary.LittleEndian.PutUint32(mem[eo+0x30:], uint32(baseAddr))
	}
	return eaddr
}

func (w *WinEnv) secIndexOfRVA(rva uint32) int {
	for i := range w.secRanges {
		sr := &w.secRanges[i]
		if rva >= sr.start && rva < sr.end {
			return sr.idx
		}
	}
	return -1
}

func (w *WinEnv) installHooks() {
	imgBase := w.Image.ImageBase
	imgEnd := w.imgEnd
	origLo := w.origExecLoVA
	origHi := w.origExecHiVA
	singleOrig := w.singleOrigEx
	ptrSz := uint8(4)
	if w.Image.Is64 {
		ptrSz = 8
	}

	// Precompute VMP contiguous range so intra-VMP branches skip onFastBr completely!
	var vmpLo, vmpHi uint64
	for i := range w.secRanges {
		sr := &w.secRanges[i]
		if w.vmpSecMask[sr.idx] {
			lo := imgBase + uint64(sr.start)
			hi := imgBase + uint64(sr.end)
			if vmpLo == 0 || lo < vmpLo {
				vmpLo = lo
			}
			if hi > vmpHi {
				vmpHi = hi
			}
		}
	}
	// Verify no origExec section sits inside [vmpLo, vmpHi)
	if vmpLo < vmpHi && (origHi <= vmpLo || origLo >= vmpHi) {
		w.hasVMPSecs = true
		w.vmpLoVA = vmpLo
		w.vmpHiVA = vmpHi
		w.CPU.fastBrRange = [2]uint64{vmpLo, vmpHi}
	}

	// Hook 1: Detect OEP transition, external API stubs, and native LZMA fast-path acceleration!
	w.CPU.onFastBr = func(target uint64) bool {
		if target >= imgBase && target < imgEnd {
			if target >= origLo && target < origHi {
				rva := uint32(target - imgBase)
				isOrigExec := singleOrig
				if !isOrigExec {
					if sidx := w.secIndexOfRVA(rva); sidx >= 0 && w.origExecSec[sidx] {
						isOrigExec = true
					}
				}
				if isOrigExec {
					// VMP 3.12 mutated code occasionally borrows a `0xC3` (`ret`) or `0xC2 imm16`
					// gadget byte inside `.text` (e.g. a 1B junk byte after an import call) and
					// jumps to it to return immediately back into a VMP section!
					// Do NOT mistake such a borrowed RET gadget for OEP.
					if w.isBorrowedRetGadget(rva) {
						return false
					}
					w.OEP = rva
					w.ReachedOEP = true
					w.stopNow = true
					w.CPU.RIP = target
					return true
				}
			}
			// When HeapAlloc(probs) is active, intercept calls to VMP's LzmaDecode(vs, in, inSize, &inProc, out, outSize, &outProc)
			// and execute native Go lzma decompression in ~5ms instead of 1.3B emulated VM instructions!
			if w.lzmaActive && w.tryFastLzma(target) {
				return true
			}
			return false
		}
		if api, ok := w.StubToAPI[target]; ok {
			w.handleStubCall(api)
			return true
		}
		if target == 0xDEAD_5E40 && w.sehCtxVA != 0 {
			// SEH handler returned ExceptionContinueExecution -> restore CONTEXT32!
			ctxVA := w.sehCtxVA
			w.sehCtxVA = 0
			c := w.CPU
			c.Regs[RDI], _ = c.ReadMem(ctxVA+0x9C, 4)
			c.Regs[RSI], _ = c.ReadMem(ctxVA+0xA0, 4)
			c.Regs[RBX], _ = c.ReadMem(ctxVA+0xA4, 4)
			c.Regs[RDX], _ = c.ReadMem(ctxVA+0xA8, 4)
			c.Regs[RCX], _ = c.ReadMem(ctxVA+0xAC, 4)
			c.Regs[RAX], _ = c.ReadMem(ctxVA+0xB0, 4)
			c.Regs[RBP], _ = c.ReadMem(ctxVA+0xB4, 4)
			c.RIP, _ = c.ReadMem(ctxVA+0xB8, 4)
			f, _ := c.ReadMem(ctxVA+0xC0, 4)
			c.Flags = (f &^ FlagTF) | 0x202
			c.Regs[RSP], _ = c.ReadMem(ctxVA+0xC4, 4)
			return true
		}
		return false
	}

	// Hook 2: Direct SYSCALL / INT 2E / SYSENTER handler
	w.CPU.OnSyscall = func(cpu *CPU, ins Inst) bool {
		w.handleSyscall(ins)
		return true
	}

	// Hook 3: Track writes inside PE image ONLY (zero overhead on stack/heap writes!)
	w.CPU.onImgWrite = func(rva uint32, size uint8, val uint64) {
		if sidx := w.secIndexOfRVA(rva); sidx >= 0 && !w.secTouched[sidx] {
			w.secTouched[sidx] = true
			w.UnpackedSecs[sidx] = true
		}
		if size == ptrSz && val >= 0x10000 {
			w.WrittenSlots[rva] = val
		}
	}
}

// RunToOEP executes the target binary's VMP EP loader until control transfers out of VMP
// sections into an original executable section (setting ReachedOEP=true and OEP=rva),
// or until maxSteps is reached or a fatal error occurs.
func (w *WinEnv) RunToOEP(maxSteps uint64) error {
	if w.Image == nil {
		return fmt.Errorf("winenv: nil image")
	}
	if maxSteps == 0 {
		maxSteps = 4_000_000_000
	}
	// If EP is already inside an original executable section (non-packed, non-VMP EP), record immediately.
	epRVA := w.Image.EntryPoint
	if sidx := w.secIndexOfRVA(epRVA); sidx >= 0 && w.origExecSec[sidx] {
		w.OEP = epRVA
		w.ReachedOEP = true
		return nil
	}

	// Setup DllMain(hModule, DLL_PROCESS_ATTACH=1, lpReserved=0) arguments when target is a PE DLL!
	// Without fdwReason=1 (DLL_PROCESS_ATTACH), VMP's DLL entry stub skips unpacking/IAT init and
	// immediately executes `ret` back to our sentinel return address!
	var retSentinel uint64
	if w.Image.Is64 {
		retSentinel = 0xDEAD_BEEF_0000_0000
		if w.Image.IsDLL {
			w.CPU.Regs[RCX] = w.Image.ImageBase // hinstDLL
			w.CPU.Regs[RDX] = 1                 // DLL_PROCESS_ATTACH
			w.CPU.Regs[R8] = 0                  // lpvReserved
		}
		w.CPU.push(retSentinel, 8)
	} else {
		retSentinel = 0xDEAD_BEEF
		if w.Image.IsDLL {
			// x86 stdcall DllMain(hModule, fdwReason=1, lpvReserved=0)
			w.CPU.push(0, 4)
			w.CPU.push(1, 4)
			w.CPU.push(uint64(uint32(w.Image.ImageBase)), 4)
		}
		w.CPU.push(retSentinel, 4)
	}

	w.CPU.RIP = w.Image.ImageBase + uint64(epRVA)
	w.stopNow = false
	w.abortErr = nil

	// Tight execution loop (zero allocations, zero 88-byte Inst copies via decodePtrAt!)
	cpu := w.CPU
	cache := cpu.Cache
	imgBase := w.Image.ImageBase
	imgEnd := w.imgEnd
	is64 := cpu.Is64
	var scratch Inst
	var steps uint64
	onProg := w.OnProgress

	for steps < maxSteps && !w.stopNow {
		if onProg != nil && (steps&0x3FFFFF) == 0 && steps > 0 {
			onProg(steps, len(w.UnpackedSecs), len(w.WrittenSlots))
		}
		pc := cpu.RIP
		if !is64 {
			pc &= 0xFFFFFFFF
		}
		if pc == retSentinel {
			// Clean return from DllMain (e.g., DLL with no original DllMain or VMP-protected DllMain
			// that finished unpacking & IAT initialization and returned TRUE cleanly!).
			w.ReachedOEP = true
			break
		}
		var ins *Inst
		if pc >= imgBase && pc < imgEnd {
			ins = cache.decodePtrAt(pc)
		} else {
			if api, ok := w.StubToAPI[pc]; ok {
				w.handleStubCall(api)
				continue
			}
			ins = cpu.fetchInstPtr(pc, &scratch)
		}
		if ins == nil {
			return fmt.Errorf("winenv: decode failed at 0x%x after %d steps", pc, steps)
		}
		// Check x86 Trap Flag (TF=1) BEFORE executing the instruction (Intel SDM:
		// POPF setting TF takes effect AFTER the NEXT instruction completes, raising
		// STATUS_SINGLE_STEP 0x80000004 via SEH — used by VMP CheckDebugger!).
		trapPending := !is64 && (cpu.Flags&FlagTF) != 0 && ins.Op != OpPOPF
		nextPC := pc + uint64(ins.Len)
		if !is64 {
			nextPC &= 0xFFFFFFFF
		}
		cpu.RIP = nextPC
		cpu.Steps++
		steps++
		if err := cpu.execInst(ins, nextPC); err != nil {
			return fmt.Errorf("winenv: %w (after %d steps)", err, steps)
		}
		if trapPending && !w.stopNow {
			w.dispatchSEH32(0x80000004) // STATUS_SINGLE_STEP
		}
	}

	if w.abortErr != nil {
		return w.abortErr
	}
	if !w.ReachedOEP {
		return fmt.Errorf("winenv: did not reach OEP within %d steps (stopped at RIP=0x%x)", steps, cpu.RIP)
	}
	return nil
}

// LookupStub maps a synthetic API stub VA back to its ResolvedAPI.
// Safe for concurrent reads from multiple goroutines once RunToOEP has completed!
func (w *WinEnv) LookupStub(va uint64) (ResolvedAPI, bool) {
	api, ok := w.StubToAPI[va]
	return api, ok
}

type lzmaCountingReader struct {
	data []byte
	pos  int
}

func (r *lzmaCountingReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	n := copy(p, r.data[r.pos:])
	r.pos += n
	return n, nil
}

// tryFastLzma detects VMP's LzmaDecode(CLzmaDecoderState *vs, in, inSize, *inProcessed, out, outSize, *outProcessed)
// call while the LZMA probability table allocation is live, decompresses directly with Go's native lzma reader,
// updates output memory, *inProcessed, *outProcessed, RAX=0, and returns cleanly to the caller.
func (w *WinEnv) tryFastLzma(target uint64) bool {
	cpu := w.CPU
	probsVA := w.lzmaProbsVA
	if probsVA == 0 {
		return false
	}
	imgBase := w.Image.ImageBase
	imgEnd := w.imgEnd

	var vs, inVA, inSize, inProcVA, outVA, outSize, outProcVA, retVA uint64
	if w.Image.Is64 {
		vs = cpu.Regs[RCX]
		if vs < cpu.StackBase || vs+24 > cpu.StackBase+uint64(len(cpu.StackMem)) {
			// Also allow vs on heap
			if vs < w.heapBase || vs+24 > w.heapEnd {
				return false
			}
		}
		p, ok := cpu.ReadMem(vs+16, 8)
		if !ok || p != probsVA {
			return false
		}
		inVA = cpu.Regs[RDX]
		inSize = cpu.Regs[R8]
		inProcVA = cpu.Regs[R9]
		sp := cpu.Regs[RSP]
		var ok1, ok2, ok3, ok4 bool
		retVA, ok1 = cpu.ReadMem(sp, 8)
		outVA, ok2 = cpu.ReadMem(sp+0x28, 8)
		outSize, ok3 = cpu.ReadMem(sp+0x30, 8)
		outProcVA, ok4 = cpu.ReadMem(sp+0x38, 8)
		if !ok1 || !ok2 || !ok3 || !ok4 {
			return false
		}
	} else {
		esp := uint64(uint32(cpu.Regs[RSP]))
		var ok0, ok1, ok2, ok3, ok4, ok5, ok6, ok7 bool
		retVA, ok0 = cpu.ReadMem(esp, 4)
		vs, ok1 = cpu.ReadMem(esp+4, 4)
		if !ok0 || !ok1 {
			return false
		}
		if (vs < cpu.StackBase || vs+16 > cpu.StackBase+uint64(len(cpu.StackMem))) &&
			(vs < w.heapBase || vs+16 > w.heapEnd) {
			return false
		}
		p, ok := cpu.ReadMem(vs+12, 4)
		if !ok || p != probsVA {
			return false
		}
		inVA, ok2 = cpu.ReadMem(esp+8, 4)
		inSize, ok3 = cpu.ReadMem(esp+12, 4)
		inProcVA, ok4 = cpu.ReadMem(esp+16, 4)
		outVA, ok5 = cpu.ReadMem(esp+20, 4)
		outSize, ok6 = cpu.ReadMem(esp+24, 4)
		outProcVA, ok7 = cpu.ReadMem(esp+28, 4)
		if !ok2 || !ok3 || !ok4 || !ok5 || !ok6 || !ok7 {
			return false
		}
	}

	// Validate arguments strictly so we NEVER false-trigger on internal helpers!
	if retVA < imgBase || retVA >= imgEnd || retVA == target {
		return false
	}
	if inVA < imgBase || inVA >= imgEnd || outVA < imgBase || outVA >= imgEnd {
		return false
	}
	if inSize == 0 || outSize == 0 {
		return false
	}
	lc64, ok1 := cpu.ReadMem(vs, 4)
	lp64, ok2 := cpu.ReadMem(vs+4, 4)
	pb64, ok3 := cpu.ReadMem(vs+8, 4)
	if !ok1 || !ok2 || !ok3 || lc64 > 8 || lp64 > 4 || pb64 > 4 {
		return false
	}
	// Validate that inProcVA and outProcVA point to valid writable memory (stack or heap)
	// and differ from outVA/inVA, preventing false triggers on random CALL/RET frames.
	if inProcVA != 0 && !w.isStackOrHeap(inProcVA, 8) {
		return false
	}
	if outProcVA != 0 && !w.isStackOrHeap(outProcVA, 8) {
		return false
	}
	if inProcVA == 0 || outProcVA == 0 {
		return false
	}

	// Guard against re-triggering on an already-decompressed (inVA, outVA) pair:
	// Right after LzmaDecode returns to retVA, VMP's VM re-entry stub (`call vm_reentry`)
	// runs with the exact same RCX/RDX/stack arguments still live!
	if inVA == w.lzmaLastIn && outVA == w.lzmaLastOut {
		return false
	}
	// Check that first byte of raw LZMA range-coder stream is 0x00 (required by LZMA spec!)
	inOff := inVA - imgBase
	if inOff >= uint64(len(cpu.ImgMem)) || cpu.ImgMem[inOff] != 0x00 {
		return false
	}

	inSlice := cpu.ImgMem[inOff:]
	if inSize < uint64(len(inSlice)) {
		inSlice = inSlice[:inSize]
	}

	// Build standard 13-byte LZMA header with unknown uncompressed size (stops cleanly on EOS marker!)
	var hdr [13]byte
	hdr[0] = byte((pb64*5+lp64)*9 + lc64)
	binary.LittleEndian.PutUint32(hdr[1:5], 1<<24) // 16 MB dictionary
	binary.LittleEndian.PutUint64(hdr[5:13], ^uint64(0))

	cr := &lzmaCountingReader{data: inSlice}
	lr, err := lzma.NewReader(io.MultiReader(bytes.NewReader(hdr[:]), cr))
	if err != nil {
		return false
	}
	outOff := outVA - imgBase
	maxOut := uint64(len(cpu.ImgMem)) - outOff
	if outSize < maxOut {
		maxOut = outSize
	}
	dec, err := io.ReadAll(io.LimitReader(lr, int64(maxOut)+1))
	if err != nil || uint64(len(dec)) > maxOut {
		return false
	}

	// Write decompressed section directly into ImgMem & invalidate decode cache!
	copy(cpu.ImgMem[outOff:outOff+uint64(len(dec))], dec)
	if cpu.Cache != nil {
		cpu.Cache.InvalidateRange(outVA, uint64(len(dec)))
	}
	// Mark every touched section in UnpackedSecs
	startRVA := uint32(outOff)
	endRVA := startRVA + uint32(len(dec))
	for i := range w.secRanges {
		sr := &w.secRanges[i]
		if sr.end > startRVA && sr.start < endRVA {
			if !w.secTouched[sr.idx] {
				w.secTouched[sr.idx] = true
				w.UnpackedSecs[sr.idx] = true
			}
		}
	}

	// Write *inSizeProcessed and *outSizeProcessed, set RAX=0 (LZMA_RESULT_OK), and return!
	// Record (inVA, outVA) so the immediately-following VM re-entry `call` cannot re-trigger!
	w.lzmaLastIn = inVA
	w.lzmaLastOut = outVA
	if w.Image.Is64 {
		if inProcVA != 0 {
			cpu.WriteMem(inProcVA, 8, uint64(cr.pos))
		}
		if outProcVA != 0 {
			cpu.WriteMem(outProcVA, 8, uint64(len(dec)))
		}
		cpu.Regs[RAX] = 0
		cpu.Regs[RSP] += 8
		cpu.RIP = retVA
	} else {
		if inProcVA != 0 {
			cpu.WriteMem(inProcVA, 4, uint64(cr.pos))
		}
		if outProcVA != 0 {
			cpu.WriteMem(outProcVA, 4, uint64(len(dec)))
		}
		cpu.WriteReg(RAX, 4, 0)
		cpu.WriteReg(RSP, 4, uint64(uint32(cpu.Regs[RSP])+4))
		cpu.RIP = retVA
	}
	return true
}

func (w *WinEnv) isStackOrHeap(va uint64, sz uint64) bool {
	if va >= w.CPU.StackBase && va+sz <= w.CPU.StackBase+uint64(len(w.CPU.StackMem)) {
		return true
	}
	if va >= w.heapBase && va+sz <= w.heapEnd {
		return true
	}
	return false
}

// isBorrowedRetGadget returns true if rva is a single-instruction gadget inside original
// `.text` borrowed by VMP's mutated loader code (such as `ret` returning into a VMP section
// or indirect `jmp reg` whose register holds a VMP section address), NOT the program's OEP.
func (w *WinEnv) isBorrowedRetGadget(rva uint32) bool {
	if int(rva) >= len(w.CPU.ImgMem) {
		return false
	}
	b := w.CPU.ImgMem[rva]
	// Case 1: `ret` / `ret imm16` whose return address on top of stack lands in a VMP section
	if b == 0xC3 || b == 0xC2 {
		psz := uint8(4)
		if w.Image.Is64 {
			psz = 8
		}
		retVA, ok := w.CPU.ReadMem(w.CPU.Regs[RSP], psz)
		if !ok || retVA < w.Image.ImageBase || retVA >= w.imgEnd {
			return false
		}
		retSec := w.secIndexOfRVA(uint32(retVA - w.Image.ImageBase))
		return retSec >= 0 && w.vmpSecMask[retSec]
	}
	// Case 2: indirect `jmp reg` (`FF E0..E7` or REX.B + `FF E0..E7`) jumping straight back into VMP!
	if b == 0xFF || (w.Image.Is64 && (b&0xF0) == 0x40) {
		ins := Decode(w.CPU.ImgMem[rva:], w.Image.Is64)
		if ins.Op == OpJMP && ins.NumOps == 1 && ins.Ops[0].Kind == OperReg {
			tgt := w.CPU.ReadReg(ins.Ops[0].Reg, ins.Ops[0].Size)
			if tgt >= w.Image.ImageBase && tgt < w.imgEnd {
				sec := w.secIndexOfRVA(uint32(tgt - w.Image.ImageBase))
				return sec >= 0 && w.vmpSecMask[sec]
			}
		}
	}
	return false
}

// dispatchSEH32 delivers a 32-bit Windows Structured Exception (e.g. STATUS_SINGLE_STEP 0x80000004)
// to the top handler registered at FS:[0] (TEB32.ExceptionList), matching KiUserExceptionDispatcher.
func (w *WinEnv) dispatchSEH32(excCode uint32) bool {
	cpu := w.CPU
	sehPtr, ok := cpu.ReadMem(w.tebBase, 4)
	if !ok || sehPtr == 0 || sehPtr == 0xFFFFFFFF {
		cpu.Flags &^= FlagTF
		return false
	}
	handler, ok := cpu.ReadMem(sehPtr+4, 4)
	if !ok || handler < w.Image.ImageBase || handler >= w.imgEnd {
		cpu.Flags &^= FlagTF
		return false
	}

	// Clear TF before entering handler (hardware clears TF on #DB delivery)
	cpu.Flags &^= FlagTF

	// Allocate EXCEPTION_RECORD32 (0x50B) + CONTEXT32 (0x2CC B) + DispatcherContext on stack
	origESP := uint64(uint32(cpu.Regs[RSP]))
	excVA := (origESP - 0x400) &^ 0xF
	ctxVA := excVA + 0x60
	dispVA := excVA + 0x360
	if b, ok := cpu.ReadBytes(excVA, 0x380); ok {
		clear(b)
	}
	// EXCEPTION_RECORD32
	cpu.WriteMem(excVA+0x00, 4, uint64(excCode))
	cpu.WriteMem(excVA+0x0C, 4, cpu.RIP)
	// CONTEXT32 (CONTEXT_FULL = 0x1003F)
	cpu.WriteMem(ctxVA+0x00, 4, 0x1003F)
	cpu.WriteMem(ctxVA+0x9C, 4, cpu.Regs[RDI])
	cpu.WriteMem(ctxVA+0xA0, 4, cpu.Regs[RSI])
	cpu.WriteMem(ctxVA+0xA4, 4, cpu.Regs[RBX])
	cpu.WriteMem(ctxVA+0xA8, 4, cpu.Regs[RDX])
	cpu.WriteMem(ctxVA+0xAC, 4, cpu.Regs[RCX])
	cpu.WriteMem(ctxVA+0xB0, 4, cpu.Regs[RAX])
	cpu.WriteMem(ctxVA+0xB4, 4, cpu.Regs[RBP])
	cpu.WriteMem(ctxVA+0xB8, 4, cpu.RIP)
	cpu.WriteMem(ctxVA+0xC0, 4, cpu.Flags)
	cpu.WriteMem(ctxVA+0xC4, 4, origESP)

	// Invoke cdecl handler(excVA, sehPtr, ctxVA, dispVA) directly!
	// If handler unwinds via RtlUnwind and jumps directly to __except block, execution naturally continues!
	// If handler returns ExceptionContinueExecution (0), restore CONTEXT32 and resume!
	const sehRetSentinel = uint64(0xDEAD_5E40)
	sp := excVA - 0x20
	cpu.WriteMem(sp+0, 4, sehRetSentinel)
	cpu.WriteMem(sp+4, 4, excVA)
	cpu.WriteMem(sp+8, 4, sehPtr)
	cpu.WriteMem(sp+12, 4, ctxVA)
	cpu.WriteMem(sp+16, 4, dispVA)
	cpu.WriteReg(RSP, 4, sp)
	cpu.RIP = handler

	// If handler returns to sehRetSentinel, register a synthetic callback for restoring CONTEXT32.
	w.sehCtxVA = ctxVA
	return true
}

func (w *WinEnv) restoreFastBrRange() {
	if w.hasVMPSecs {
		w.CPU.fastBrRange = [2]uint64{w.vmpLoVA, w.vmpHiVA}
	}
}

func (w *WinEnv) heapAlloc(size uint64) uint64 {
	if size == 0 {
		size = 16
	}
	aligned := (size + 0xF) &^ 0xF
	if w.HeapCursor+aligned > w.heapEnd {
		return 0
	}
	p := w.HeapCursor
	w.HeapCursor += aligned
	return p
}

func (w *WinEnv) virtualAlloc(size uint64) uint64 {
	if size == 0 {
		size = 0x1000
	}
	// Page-align cursor
	p := (w.HeapCursor + 0xFFF) &^ 0xFFF
	aligned := (size + 0xFFF) &^ 0xFFF
	if p+aligned > w.heapEnd {
		return 0
	}
	w.HeapCursor = p + aligned
	return p
}

func (w *WinEnv) doWideCharToMultiByte(src uint64, srcLen int32, dst uint64, dstCap int32) uint32 {
	if src == 0 {
		return 0
	}
	var out []byte
	if srcLen < 0 {
		for i := 0; i < 65536; i++ {
			v, ok := w.CPU.ReadMem(src+uint64(i*2), 2)
			if !ok {
				break
			}
			out = append(out, byte(v))
			if v == 0 {
				break
			}
		}
	} else {
		if srcLen > 65536 {
			srcLen = 65536
		}
		out = make([]byte, srcLen)
		for i := int32(0); i < srcLen; i++ {
			v, _ := w.CPU.ReadMem(src+uint64(i*2), 2)
			out[i] = byte(v)
		}
	}
	if dstCap == 0 || dst == 0 {
		return uint32(len(out))
	}
	n := len(out)
	if int32(n) > dstCap {
		n = int(dstCap)
	}
	w.CPU.WriteBytes(dst, out[:n])
	return uint32(n)
}

func (w *WinEnv) doMultiByteToWideChar(src uint64, srcLen int32, dst uint64, dstCap int32) uint32 {
	if src == 0 {
		return 0
	}
	var out []uint16
	if srcLen < 0 {
		for i := 0; i < 65536; i++ {
			v, ok := w.CPU.ReadMem(src+uint64(i), 1)
			if !ok {
				break
			}
			out = append(out, uint16(v))
			if v == 0 {
				break
			}
		}
	} else {
		if srcLen > 65536 {
			srcLen = 65536
		}
		out = make([]uint16, srcLen)
		for i := int32(0); i < srcLen; i++ {
			v, _ := w.CPU.ReadMem(src+uint64(i), 1)
			out[i] = uint16(v)
		}
	}
	if dstCap == 0 || dst == 0 {
		return uint32(len(out))
	}
	n := len(out)
	if int32(n) > dstCap {
		n = int(dstCap)
	}
	for i := 0; i < n; i++ {
		w.CPU.WriteMem(dst+uint64(i*2), 2, uint64(out[i]))
	}
	return uint32(n)
}

func (w *WinEnv) readCString(addr uint64, maxLen int) string {
	if addr == 0 {
		return ""
	}
	var buf []byte
	for i := 0; i < maxLen; i++ {
		v, ok := w.CPU.ReadMem(addr+uint64(i), 1)
		if !ok || v == 0 {
			break
		}
		buf = append(buf, byte(v))
	}
	return string(buf)
}

func (w *WinEnv) readUTF16String(addr uint64, maxChars int) string {
	if addr == 0 {
		return ""
	}
	var u16 []uint16
	for i := 0; i < maxChars; i++ {
		v, ok := w.CPU.ReadMem(addr+uint64(i*2), 2)
		if !ok || v == 0 {
			break
		}
		u16 = append(u16, uint16(v))
	}
	return string(utf16.Decode(u16))
}

func (w *WinEnv) readUnicodeString(ustrPtr uint64) string {
	if ustrPtr == 0 {
		return ""
	}
	uLen, ok := w.CPU.ReadMem(ustrPtr, 2)
	if !ok || uLen == 0 {
		return ""
	}
	var bufPtr uint64
	if w.Image.Is64 {
		bufPtr, ok = w.CPU.ReadMem(ustrPtr+8, 8)
	} else {
		bufPtr, ok = w.CPU.ReadMem(ustrPtr+4, 4)
	}
	if !ok || bufPtr == 0 {
		return ""
	}
	nChars := int(uLen / 2)
	if nChars > 512 {
		nChars = 512
	}
	u16 := make([]uint16, 0, nChars)
	for i := 0; i < nChars; i++ {
		c, ok := w.CPU.ReadMem(bufPtr+uint64(i*2), 2)
		if !ok {
			break
		}
		u16 = append(u16, uint16(c))
	}
	return string(utf16.Decode(u16))
}

// stdcallArgCount gives the number of 32-bit stack arguments popped by stdcall Windows APIs on x86.
var stdcallArgCount = map[string]int{
	"GetProcessHeap":                 0,
	"GetLastError":                   0,
	"GetCurrentProcess":              0,
	"GetCurrentProcessId":            0,
	"GetCurrentThread":               0,
	"GetCurrentThreadId":             0,
	"GetTickCount":                   0,
	"IsDebuggerPresent":              0,
	"GetVersion":                     0,
	"TlsAlloc":                       0,
	"FlsAlloc":                       1,
	"FlsGetValue":                    1,
	"FlsFree":                        1,
	"FlsSetValue":                    2,
	"EnterCriticalSection":           1,
	"LeaveCriticalSection":           1,
	"DeleteCriticalSection":          1,
	"InitializeCriticalSection":      1,
	"InitializeCriticalSectionAndSpinCount": 2,
	"InitializeCriticalSectionEx":    3,
	"DecodePointer":                  1,
	"EncodePointer":                  1,
	"GetCommandLineA":                0,
	"GetCommandLineW":                0,
	"GetStartupInfoA":                1,
	"GetStartupInfoW":                1,
	"GetACP":                         0,
	"GetOEMCP":                       0,
	"GetCPInfo":                      2,
	"GetEnvironmentStringsW":         0,
	"FreeEnvironmentStringsW":        1,
	"GetFileType":                    1,
	"HeapSize":                       3,
	"HeapSetInformation":             4,
	"SetHandleCount":                 1,
	"IsProcessorFeaturePresent":      1,
	"SetUnhandledExceptionFilter":    1,
	"UnhandledExceptionFilter":       1,
	"InterlockedIncrement":           1,
	"InterlockedDecrement":           1,
	"InterlockedExchange":            2,
	"InterlockedExchangeAdd":         2,
	"InterlockedCompareExchange":     3,
	"GetStringTypeW":                 4,
	"GetStringTypeA":                 5,
	"LCMapStringW":                   6,
	"LCMapStringA":                   6,
	"MultiByteToWideChar":            6,
	"WideCharToMultiByte":            8,
	"IsValidCodePage":                1,
	"GetConsoleCP":                   0,
	"GetConsoleMode":                 2,
	"CreateToolhelp32Snapshot":       2,
	"Thread32First":                  2,
	"Thread32Next":                   2,
	"OpenThread":                     3,
	"SuspendThread":                  1,
	"ResumeThread":                   1,
	"TerminateProcess":               2,
	"GetThreadContext":               2,
	"SetThreadContext":               2,
	"VirtualQueryEx":                 4,
	"GetCurrentDirectoryW":           2,
	"GetCurrentDirectoryA":           2,
	"GetSystemDirectoryW":            2,
	"GetSystemDirectoryA":            2,
	"GetWindowsDirectoryW":           2,
	"GetWindowsDirectoryA":           2,
	"LoadLibraryA":                   1,
	"LoadLibraryW":                   1,
	"GetModuleHandleA":               1,
	"GetModuleHandleW":               1,
	"FreeLibrary":                    1,
	"ExitProcess":                    1,
	"CloseHandle":                    1,
	"GetStdHandle":                   1,
	"SetLastError":                   1,
	"Sleep":                          1,
	"TlsGetValue":                    1,
	"TlsFree":                        1,
	"GetSystemInfo":                  1,
	"GetNativeSystemInfo":            1,
	"GetVersionExA":                  1,
	"GetVersionExW":                  1,
	"GetSystemTimeAsFileTime":        1,
	"HeapDestroy":                    1,
	"LocalFree":                      1,
	"GlobalFree":                     1,
	"QueryPerformanceCounter":        1,
	"QueryPerformanceFrequency":      1,
	"RtlGetVersion":                  1,
	"ZwClose":                        1,
	"NtClose":                        1,
	"GetProcAddress":                 2,
	"LocalAlloc":                     2,
	"GlobalAlloc":                    2,
	"IsWow64Process":                 2,
	"CheckRemoteDebuggerPresent":     2,
	"TlsSetValue":                    2,
	"RtlInitUnicodeString":           2,
	"ZwUnmapViewOfSection":           2,
	"NtUnmapViewOfSection":           2,
	"ZwTerminateProcess":             2,
	"NtTerminateProcess":             2,
	"ZwDelayExecution":               2,
	"NtDelayExecution":               2,
	"ZwCreateDebugObject":            4,
	"NtCreateDebugObject":            4,
	"HeapAlloc":                      3,
	"HeapFree":                       3,
	"HeapCreate":                     3,
	"VirtualFree":                    3,
	"VirtualQuery":                   3,
	"GetModuleFileNameA":             3,
	"GetModuleFileNameW":             3,
	"GetModuleHandleExA":             3,
	"GetModuleHandleExW":             3,
	"LoadLibraryExA":                 3,
	"LoadLibraryExW":                 3,
	"FlushInstructionCache":          3,
	"RtlAllocateHeap":                3,
	"RtlFreeHeap":                    3,
	"ZwOpenSection":                  3,
	"NtOpenSection":                  3,
	"ZwFlushInstructionCache":        3,
	"NtFlushInstructionCache":        3,
	"VirtualAlloc":                   4,
	"VirtualProtect":                 4,
	"RtlUnwind":                      4,
	"HeapReAlloc":                    4,
	"MessageBoxA":                    4,
	"MessageBoxW":                    4,
	"LdrLoadDll":                     4,
	"LdrGetDllHandle":                4,
	"LdrGetProcedureAddress":         4,
	"ZwFreeVirtualMemory":            4,
	"NtFreeVirtualMemory":            4,
	"ZwQuerySystemInformation":       4,
	"NtQuerySystemInformation":       4,
	"ZwSetInformationThread":         4,
	"NtSetInformationThread":         4,
	"ZwSetInformationProcess":        4,
	"NtSetInformationProcess":        4,
	"WriteFile":                      5,
	"ReadFile":                       5,
	"ZwProtectVirtualMemory":         5,
	"NtProtectVirtualMemory":         5,
	"ZwQueryInformationProcess":      5,
	"NtQueryInformationProcess":      5,
	"ZwQueryInformationThread":       5,
	"NtQueryInformationThread":       5,
	"ZwQueryInformationFile":         5,
	"NtQueryInformationFile":         5,
	"ZwQueryObject":                  5,
	"NtQueryObject":                  5,
	"ZwQuerySection":                 5,
	"NtQuerySection":                 5,
	"ZwOpenFile":                     6,
	"NtOpenFile":                     6,
	"ZwAllocateVirtualMemory":        6,
	"NtAllocateVirtualMemory":        6,
	"ZwQueryVirtualMemory":           6,
	"NtQueryVirtualMemory":           6,
	"ZwRaiseHardError":               6,
	"NtRaiseHardError":               6,
	"ZwCreateSection":                7,
	"NtCreateSection":                7,
	"ZwMapViewOfSection":             10,
	"NtMapViewOfSection":             10,
}

// Standard Windows 10 20H2–22H2 (build 19045, matching our PEB OSBuildNumber=19045) x64 SSNs.
// VMP 3.5–3.8 uses hardcoded OSBuildNumber-indexed SSNs for inline `syscall` instructions
// rather than reading our synthetic ntdll stub indices, whereas VMP 3.12 reads `zwSorted` SSNs
// or calls ntdll stubs directly.
var win10x64SSNs = map[uint32]string{
	0x0002: "ZwDeviceIoControlFile",
	0x0006: "ZwReadFile",
	0x0008: "ZwWriteFile",
	0x000D: "ZwSetInformationThread",
	0x000F: "ZwClose",
	0x0010: "ZwQueryObject",
	0x0011: "ZwQueryInformationFile",
	0x0018: "ZwAllocateVirtualMemory",
	0x0019: "ZwQueryInformationProcess",
	0x001C: "ZwSetInformationProcess",
	0x001E: "ZwFreeVirtualMemory",
	0x0023: "ZwQueryVirtualMemory",
	0x0025: "ZwQueryInformationThread",
	0x0028: "ZwMapViewOfSection",
	0x002A: "ZwUnmapViewOfSection",
	0x002C: "ZwTerminateProcess",
	0x0033: "ZwOpenFile",
	0x0034: "ZwDelayExecution",
	0x0036: "ZwQuerySystemInformation",
	0x0037: "ZwOpenSection",
	0x0043: "ZwContinue",
	0x004A: "ZwCreateSection",
	0x0050: "ZwProtectVirtualMemory",
	0x0051: "ZwQuerySection",
	0x0055: "ZwCreateFile",
	0x0065: "ZwFlushInstructionCache",
	0x00A4: "ZwCreateDebugObject",
	0x00A6: "ZwCreateDebugObject",
	0x00F2: "ZwGetContextThread",
	0x0169: "ZwRaiseHardError",
	0x018B: "ZwSetContextThread",
}

func (w *WinEnv) handleSyscall(ins Inst) {
	cpu := w.CPU
	if w.Image.Is64 {
		ssn := uint32(cpu.Regs[RAX])
		var fname string
		// If ntdll stub bytes don't contain `mov eax, zwIdx; syscall`, VMP is using
		// hardcoded Windows 10 19045 x64 SSNs selected via PEB.OSBuildNumber (19045).
		if name, ok := win10x64SSNs[ssn]; ok {
			fname = name
		} else if int(ssn) < len(w.zwSorted) {
			fname = w.zwSorted[ssn]
		}
		// x64 syscall ABI: args in R10, RDX, R8, R9, then stack [RSP+0x28], [RSP+0x30], ...
		a0 := cpu.Regs[R10]
		a1 := cpu.Regs[RDX]
		a2 := cpu.Regs[R8]
		a3 := cpu.Regs[R9]
		rv := w.dispatchNt64(fname, a0, a1, a2, a3, true)
		cpu.Regs[RAX] = rv
		return
	}
	// 32-bit INT 2E / SYSENTER: EAX = SSN, EDX = pointer to stack frame.
	// For SYSENTER (Windows KiFastSystemCall):
	//   [EDX+0x00] = inner return address (KiFastSystemCallRet)
	//   [EDX+0x04] = caller return address (after `call ZwFoo`)
	//   [EDX+0x08] = arg0, [EDX+0x0C] = arg1, ...
	//   AND SYSEXIT returns directly to [EDX+0x00] (popping inner return into EIP, ESP = EDX+4)
	//   OR if VMP executes `sysenter` inline and expects return via `ret` at [EDX+0x00]:
	//   Look closely: KiFastSystemCall is `mov edx, esp; sysenter`, and KiFastSystemCallRet is `ret`.
	//   When VMP invokes `sysenter` directly with `[EDX+0x00]` = return address into VMP VM,
	//   Windows SYSEXIT jumps to `KiFastSystemCallRet` (`ret`) which pops `[EDX+0x00]` and jumps there!
	// For INT 0x2E: EDX points directly to arg0 (`[EDX+0x00] = arg0`), and IRET resumes at next instruction.
	ssn := uint32(cpu.Regs[RAX])
	var fname string
	if int(ssn) < len(w.zwSorted) {
		fname = w.zwSorted[ssn]
	}
	edx := uint64(uint32(cpu.Regs[RDX]))
	var args [12]uint32
	if ins.Op == OpSYSENTER {
		for i := 0; i < 12; i++ {
			v, _ := cpu.ReadMem(edx+8+uint64(i*4), 4)
			args[i] = uint32(v)
		}
		rv := w.dispatchNt32(fname, args[:])
		cpu.WriteReg(RAX, 4, uint64(rv))
		// Emulate SYSEXIT -> KiFastSystemCallRet (`ret`): pop [EDX] into EIP, ESP = EDX + 4!
		if retAddr, ok := cpu.ReadMem(edx, 4); ok && retAddr >= w.Image.ImageBase && retAddr < w.imgEnd {
			cpu.WriteReg(RSP, 4, edx+4)
			cpu.RIP = retAddr
		}
		return
	}
	for i := 0; i < 12; i++ {
		v, _ := cpu.ReadMem(edx+uint64(i*4), 4)
		args[i] = uint32(v)
	}
	rv := w.dispatchNt32(fname, args[:])
	cpu.WriteReg(RAX, 4, uint64(rv))
}

func (w *WinEnv) handleStubCall(api ResolvedAPI) {
	cpu := w.CPU
	if w.Image.Is64 {
		// x64 calling convention: RCX, RDX, R8, R9, stack [RSP+0x28], [RSP+0x30], ...
		// Return address is at [RSP]. Pop it and return to caller!
		retAddr, ok := cpu.pop(8)
		if !ok {
			w.abortErr = fmt.Errorf("winenv: failed to pop x64 return address at %s!%s", api.DLL, api.Name)
			w.stopNow = true
			return
		}
		// Note: we pass rsp BEFORE pop (i.e. current RSP - 8) conceptually,
		// so stack arg 5 (0-based idx 4) was at [oldRSP+0x28] == [newRSP+0x20]!
		a0, a1, a2, a3 := cpu.Regs[RCX], cpu.Regs[RDX], cpu.Regs[R8], cpu.Regs[R9]
		var rv uint64
		if api.DLL == "ntdll.dll" && (strings.HasPrefix(api.Name, "Zw") || strings.HasPrefix(api.Name, "Nt")) {
			rv = w.dispatchNt64(api.Name, a0, a1, a2, a3, false)
		} else {
			rv = w.dispatchWinAPI64(api.DLL, api.Name, a0, a1, a2, a3)
		}
		cpu.Regs[RAX] = rv
		cpu.RIP = retAddr
		return
	}

	// x86 32-bit stdcall calling convention: [ESP] = retAddr, [ESP+4+i*4] = arg i
	esp := uint64(uint32(cpu.Regs[RSP]))
	retAddr, ok := cpu.ReadMem(esp, 4)
	if !ok {
		w.abortErr = fmt.Errorf("winenv: failed to read x86 return address at %s!%s", api.DLL, api.Name)
		w.stopNow = true
		return
	}
	nargs := stdcallArgCount[api.Name]
	var args [12]uint32
	for i := 0; i < 12; i++ {
		v, _ := cpu.ReadMem(esp+4+uint64(i*4), 4)
		args[i] = uint32(v)
	}
	var rv uint32
	if api.DLL == "ntdll.dll" && (strings.HasPrefix(api.Name, "Zw") || strings.HasPrefix(api.Name, "Nt")) {
		rv = w.dispatchNt32(api.Name, args[:])
	} else {
		rv = w.dispatchWinAPI32(api.DLL, api.Name, args[:])
	}
	cpu.WriteReg(RAX, 4, uint64(rv))
	cpu.WriteReg(RSP, 4, esp+4+uint64(nargs*4))
	cpu.RIP = retAddr
}

// stackArg64 reads the k-th argument (k >= 4, 0-based) on x64.
// When called from handleStubCall (retAddr already popped), arg4 is at [RSP+0x20], arg5 at [RSP+0x28]...
// When called from inline syscall, arg4 is at [RSP+0x28] (if called via wrapper) or [RSP+0x20].
func (w *WinEnv) stackArg64(k int, isSyscall bool) uint64 {
	off := uint64(k * 8)
	if isSyscall {
		off = uint64((k + 1) * 8)
	}
	v, _ := w.CPU.ReadMem(w.CPU.Regs[RSP]+off, 8)
	return v
}

// isAntiVMProbeDLL returns true for sandbox/VM/analysis DLLs probed by VMP CheckVirtualMachine.
func isAntiVMProbeDLL(name string) bool {
	low := normalizeDLLName(name)
	for _, needle := range []string{
		"sbiedll", "vbox", "vmware", "vmcheck", "wpespy", "snxhk", "sxin",
		"cmdvrt", "dir_watch", "api_log", "pstorec", "cuckoomon", "avghook",
	} {
		if strings.Contains(low, needle) {
			return true
		}
	}
	return false
}

// isAntiDebugDevicePath returns true for anti-debug / anti-VM driver/device probes
// (e.g. \??\TitanHide, \??\ScyllaHide, \??\SICE, \??\VBoxMiniRdrDN, \??\HGFS, \??\vmci)
// that VMP's CheckDebugger / CheckVirtualMachine expects to fail with STATUS_OBJECT_NAME_NOT_FOUND.
func isAntiDebugDevicePath(lowPath string) bool {
	if lowPath == "" {
		return false
	}
	if strings.Contains(lowPath, "ntdll") || strings.HasSuffix(lowPath, ".exe") || strings.HasSuffix(lowPath, ".dll") {
		return false
	}
	for _, needle := range []string{
		"titanhide", "scyllahide", "sharpod", "hyperhide", "sice", "ntice", "syser",
		"vbox", "vmware", "hgfs", "vmci", "qemu", "vmmouse", "vmbus", "xen", "parallels",
	} {
		if strings.Contains(lowPath, needle) {
			return true
		}
	}
	// Any raw device probe `\??\<dev>` without a drive letter `:` is a driver probe
	if strings.HasPrefix(lowPath, `\??\`) && !strings.Contains(lowPath, ":") {
		return true
	}
	return false
}

func (w *WinEnv) dispatchNt64(fname string, a0, a1, a2, a3 uint64, isSyscall bool) uint64 {
	cpu := w.CPU
	// Normalize Nt* -> Zw*
	norm := fname
	if strings.HasPrefix(norm, "Nt") {
		norm = "Zw" + norm[2:]
	}

	switch norm {
	case "ZwOpenSection":
		// Return STATUS_OBJECT_NAME_NOT_FOUND so VMP falls back cleanly to ZwOpenFile!
		return 0xC0000034

	case "ZwOpenFile":
		// (PHANDLE FileHandle, ACCESS_MASK, POBJECT_ATTRIBUTES ObjectAttributes, PIO_STATUS_BLOCK, ShareAccess, OpenOptions)
		// OBJECT_ATTRIBUTES64: +0x10 ObjectName (PUNICODE_STRING)
		var pathStr string
		if a2 != 0 {
			if ustrP, ok := cpu.ReadMem(a2+0x10, 8); ok {
				pathStr = w.readUnicodeString(ustrP)
			}
		}
		lowPath := strings.ToLower(pathStr)
		// Anti-debug / anti-VM probe devices MUST return STATUS_OBJECT_NAME_NOT_FOUND (0xC0000034)!
		if isAntiDebugDevicePath(lowPath) {
			return 0xC0000034
		}
		h := w.nextHandle
		w.nextHandle++
		if strings.Contains(lowPath, "ntdll") {
			w.handleKind[h] = "ntdll"
		} else {
			w.handleKind[h] = "exe"
		}
		if a0 != 0 {
			cpu.WriteMem(a0, 8, h)
		}
		return 0

	case "ZwCreateSection":
		// (PHANDLE SectionHandle, DesiredAccess, ObjectAttributes, MaxSize, PageProt, AllocAttrs, HANDLE FileHandle)
		// FileHandle is arg6 (0-based)!
		fileH := w.stackArg64(6, isSyscall)
		kind, ok := w.handleKind[fileH]
		if !ok {
			// Check adjacent stack slot in case of direct inline syscall frame without ret addr
			if isSyscall {
				altH, _ := cpu.ReadMem(cpu.Regs[RSP]+0x30, 8)
				if k2, ok2 := w.handleKind[altH]; ok2 {
					kind = k2
					ok = true
				}
			}
		}
		if !ok {
			kind = "exe"
		}
		secH := w.nextHandle
		w.nextHandle++
		w.handleKind[secH] = kind
		if a0 != 0 {
			cpu.WriteMem(a0, 8, secH)
		}
		return 0

	case "ZwMapViewOfSection":
		// (HANDLE SectionHandle, HANDLE ProcessHandle, PVOID *BaseAddress, ULONG_PTR ZeroBits,
		//  SIZE_T CommitSize, PLARGE_INTEGER SectionOffset, PSIZE_T ViewSize, ...)
		// BaseAddressPtr = a2, ViewSizePtr = arg6 (0-based)!
		kind := w.handleKind[a0]
		if kind == "" {
			kind = "ntdll"
		}
		var base, vsz uint64
		if kind == "ntdll" {
			ntd := w.dlls["ntdll.dll"]
			base = ntd.base
			vsz = ntd.size
		} else {
			base = w.rawFileBase
			vsz = w.rawFileSize
		}
		if a2 != 0 {
			cpu.WriteMem(a2, 8, base)
		}
		// Write *ViewSize = vsz (check both standard and inline-syscall frame offsets safely inside stack)
		pVsz := w.stackArg64(6, isSyscall)
		if pVsz >= cpu.StackBase && pVsz+8 <= cpu.StackBase+uint64(len(cpu.StackMem)) {
			cpu.WriteMem(pVsz, 8, vsz)
		} else if pVsz >= w.heapBase && pVsz+8 <= w.heapEnd {
			cpu.WriteMem(pVsz, 8, vsz)
		}
		if isSyscall {
			pVszAlt, _ := cpu.ReadMem(cpu.Regs[RSP]+0x30, 8)
			if pVszAlt != pVsz && pVszAlt >= cpu.StackBase && pVszAlt+8 <= cpu.StackBase+uint64(len(cpu.StackMem)) {
				cpu.WriteMem(pVszAlt, 8, vsz)
			}
		}
		return 0

	case "ZwUnmapViewOfSection", "ZwFlushInstructionCache",
		"ZwSetInformationProcess":
		return 0

	case "ZwClose":
		// VMP CheckDebugger tests ZwClose(invalidHandle) expecting STATUS_INVALID_HANDLE (0xC0000008)!
		if _, ok := w.handleKind[a0]; ok {
			delete(w.handleKind, a0)
			return 0
		}
		return 0xC0000008 // STATUS_INVALID_HANDLE

	case "ZwSetInformationThread":
		// (ThreadHandle, ThreadInformationClass, ThreadInformation, ThreadInformationLength)
		if uint32(a1) == 0x11 { // ThreadHideFromDebugger
			if uint32(a3) != 0 {
				return 0xC0000004 // STATUS_INFO_LENGTH_MISMATCH
			}
			w.threadHidden = true
		}
		return 0

	case "ZwQueryInformationThread":
		// (ThreadHandle, ThreadInformationClass, ThreadInformation, ThreadInformationLength, ReturnLength)
		infoClass := uint32(a1)
		infoBuf := a2
		infoLen := uint32(a3)
		pRetLen := w.stackArg64(4, isSyscall)
		if infoClass == 0x11 { // ThreadHideFromDebugger
			if infoLen < 1 {
				return 0xC0000004
			}
			v := uint64(0)
			if w.threadHidden {
				v = 1
			}
			if infoBuf != 0 {
				cpu.WriteMem(infoBuf, 1, v)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 1)
			}
			return 0
		}
		if infoBuf != 0 && infoLen > 0 && infoLen <= 0x1000 {
			if s, ok := cpu.ReadBytes(infoBuf, int(infoLen)); ok {
				clear(s)
			}
		}
		if pRetLen != 0 {
			cpu.WriteMem(pRetLen, 4, uint64(infoLen))
		}
		return 0

	case "ZwCreateDebugObject":
		// (PHANDLE DebugObjectHandle, ACCESS_MASK, POBJECT_ATTRIBUTES, ULONG Flags)
		h := w.nextHandle
		w.nextHandle++
		w.handleKind[h] = "debug"
		if a0 != 0 {
			cpu.WriteMem(a0, 8, h)
		}
		return 0

	case "ZwQueryObject":
		// (HANDLE, OBJECT_INFORMATION_CLASS, PVOID ObjectInformation, ULONG Length, PULONG ReturnLength)
		infoClass := uint32(a1)
		infoBuf := a2
		infoLen := uint32(a3)
		pRetLen := w.stackArg64(4, isSyscall)
		if infoClass == 2 { // ObjectTypeInformation
			const need = uint32(0x68)
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, uint64(need))
			}
			if infoBuf == 0 || infoLen < need {
				return 0xC0000004 // STATUS_INFO_LENGTH_MISMATCH
			}
			if s, ok := cpu.ReadBytes(infoBuf, int(need)); ok {
				clear(s)
				// OBJECT_TYPE_INFORMATION64: +0x00 TypeName (16B), +0x10 TotalNumberOfObjects, +0x14 TotalNumberOfHandles
				binary.LittleEndian.PutUint32(s[0x10:], 1)
				binary.LittleEndian.PutUint32(s[0x14:], 1)
			}
			return 0
		}
		return 0

	case "ZwProtectVirtualMemory":
		// (ProcessHandle, *BaseAddress, *RegionSize, NewProtect, PULONG OldProtect) -> OldProtect = arg4
		pOld := w.stackArg64(4, isSyscall)
		if pOld != 0 {
			cpu.WriteMem(pOld, 4, 0x20) // PAGE_EXECUTE_READ
		}
		return 0

	case "ZwAllocateVirtualMemory":
		// (ProcessHandle, *BaseAddress, ZeroBits, *RegionSize, AllocType, Protect)
		var reqBase, reqSize uint64
		if a1 != 0 {
			reqBase, _ = cpu.ReadMem(a1, 8)
		}
		if a3 != 0 {
			reqSize, _ = cpu.ReadMem(a3, 8)
		}
		aligned := (reqSize + 0xFFF) &^ 0xFFF
		if aligned == 0 {
			aligned = 0x1000
		}
		p := w.virtualAllocAt(reqBase, aligned)
		if a1 != 0 {
			cpu.WriteMem(a1, 8, p)
		}
		if a3 != 0 {
			cpu.WriteMem(a3, 8, aligned)
		}
		return 0

	case "ZwFreeVirtualMemory":
		return 0

	case "ZwQueryInformationProcess":
		// Anti-debug clean responses:
		// InfoClass 7 (ProcessDebugPort) -> 0
		// InfoClass 30 (ProcessDebugObjectHandle) -> STATUS_PORT_NOT_SET (0xC0000353)
		// InfoClass 31 (ProcessDebugFlags) -> 1 (not debugged!)
		infoClass := uint32(a1)
		infoBuf := a2
		infoLen := uint32(a3)
		pRetLen := w.stackArg64(4, isSyscall)
		switch infoClass {
		case 7: // ProcessDebugPort
			if infoBuf != 0 && infoLen >= 8 {
				cpu.WriteMem(infoBuf, 8, 0)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 8)
			}
			return 0
		case 30: // ProcessDebugObjectHandle
			// Windows kernel probes ReturnLength (pRetLen) and Buffer alignment BEFORE checking ProcessInformationLength!
			if pRetLen != 0 && (pRetLen < 0x10000 || (pRetLen&3) != 0) {
				return 0xC0000005 // STATUS_ACCESS_VIOLATION
			}
			if infoBuf != 0 && (infoBuf&7) != 0 {
				return 0x80000002 // STATUS_DATATYPE_MISALIGNMENT
			}
			if infoLen != 8 {
				return 0xC0000004 // STATUS_INFO_LENGTH_MISMATCH
			}
			if infoBuf != 0 {
				cpu.WriteMem(infoBuf, 8, 0)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 8)
			}
			return 0xC0000353 // STATUS_PORT_NOT_SET
		case 31: // ProcessDebugFlags
			if infoBuf != 0 && infoLen >= 4 {
				cpu.WriteMem(infoBuf, 4, 1) // NoDebugInherit = 1 (clean!)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 4)
			}
			return 0
		case 26: // ProcessWow64Information
			if infoBuf != 0 && infoLen >= 8 {
				cpu.WriteMem(infoBuf, 8, 0)
			}
			return 0
		default:
			if infoBuf != 0 && infoLen > 0 && infoLen <= 0x1000 {
				if s, ok := cpu.ReadBytes(infoBuf, int(infoLen)); ok {
					clear(s)
				}
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, uint64(infoLen))
			}
			return 0
		}

	case "ZwQuerySystemInformation":
		// Anti-debug / anti-VM clean responses:
		// Class 35 (SystemKernelDebuggerInformation): {KernelDebuggerEnabled=0, KernelDebuggerNotPresent=1}
		infoClass := uint32(a0)
		infoBuf := a1
		infoLen := uint32(a2)
		if infoClass == 35 && infoBuf != 0 && infoLen >= 2 {
			cpu.WriteMem(infoBuf, 1, 0)
			cpu.WriteMem(infoBuf+1, 1, 1)
			if a3 != 0 {
				cpu.WriteMem(a3, 4, 2)
			}
			return 0
		}
		if infoBuf != 0 && infoLen > 0 && infoLen <= 0x10000 {
			if s, ok := cpu.ReadBytes(infoBuf, int(infoLen)); ok {
				clear(s)
			}
		}
		if a3 != 0 {
			cpu.WriteMem(a3, 4, uint64(infoLen))
		}
		return 0

	case "ZwQueryVirtualMemory":
		// (ProcessHandle, BaseAddress, MemoryInformationClass, MemoryInformation, Length, ReturnLength)
		// Class 0 = MemoryBasicInformation (48 bytes on x64)
		// Class 2 = MemoryMappedFilenameInformation (UNICODE_STRING)
		baseAddr := a1
		infoClass := uint32(a2)
		infoBuf := a3
		infoLen := w.stackArg64(4, isSyscall)
		pRetLen := w.stackArg64(5, isSyscall)
		if infoClass == 0 && infoBuf != 0 && infoLen >= 48 {
			if s, ok := cpu.ReadBytes(infoBuf, 48); ok {
				clear(s)
				binary.LittleEndian.PutUint64(s[0:], baseAddr&^0xFFF) // BaseAddress
				binary.LittleEndian.PutUint64(s[8:], w.Image.ImageBase)
				binary.LittleEndian.PutUint32(s[16:], 0x40) // PAGE_EXECUTE_READWRITE
				binary.LittleEndian.PutUint64(s[24:], 0x10000)
				binary.LittleEndian.PutUint32(s[32:], 0x1000)    // MEM_COMMIT
				binary.LittleEndian.PutUint32(s[36:], 0x40)      // Protect
				binary.LittleEndian.PutUint32(s[40:], 0x1000000) // MEM_IMAGE
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 8, 48)
			}
			return 0
		}
		if infoClass == 2 && infoBuf != 0 && infoLen >= 32 {
			// Return "\Device\HarddiskVolume1\target.exe" or ntdll path
			name := `\Device\HarddiskVolume1\target.exe`
			if d, ok := w.dllByBase[baseAddr&^0xFFFFF]; ok {
				name = `\Device\HarddiskVolume1\Windows\System32\` + d.name
			} else {
				for _, d := range w.dllOrder {
					if baseAddr >= d.base && baseAddr < d.base+d.size {
						name = `\Device\HarddiskVolume1\Windows\System32\` + d.name
						break
					}
				}
			}
			u16 := utf16.Encode([]rune(name))
			byteLen := len(u16) * 2
			if uint64(16+byteLen+2) <= infoLen {
				cpu.WriteMem(infoBuf, 2, uint64(byteLen))
				cpu.WriteMem(infoBuf+2, 2, uint64(byteLen+2))
				cpu.WriteMem(infoBuf+8, 8, infoBuf+16)
				for i, ch := range u16 {
					cpu.WriteMem(infoBuf+16+uint64(i*2), 2, uint64(ch))
				}
				cpu.WriteMem(infoBuf+16+uint64(byteLen), 2, 0)
				if pRetLen != 0 {
					cpu.WriteMem(pRetLen, 8, uint64(16+byteLen+2))
				}
				return 0
			}
		}
		return 0

	case "ZwRaiseHardError":
		msg := ""
		if a3 != 0 {
			for k := uint64(0); k < a1 && k < 3; k++ {
				if pUS, ok := cpu.ReadMem(a3+k*8, 8); ok && pUS > 0x10000 {
					s := w.readUnicodeString(pUS)
					if s != "" {
						if msg != "" {
							msg += " | "
						}
						msg += s
					}
				}
			}
		}
		w.abortErr = fmt.Errorf("winenv: VMP called ZwRaiseHardError(status=0x%x, msg=%q)", uint32(a0), msg)
		w.stopNow = true
		return 0

	case "ZwTerminateProcess":
		w.abortErr = fmt.Errorf("winenv: VMP called ZwTerminateProcess(exit=0x%x)", uint32(a1))
		w.stopNow = true
		return 0
	}

	return 0
}

func (w *WinEnv) dispatchWinAPI64(dllName, fname string, a0, a1, a2, a3 uint64) uint64 {
	cpu := w.CPU
	switch fname {
	case "GetProcessHeap", "HeapCreate":
		return w.heapBase
	case "HeapDestroy", "HeapSetInformation", "LocalFree", "GlobalFree":
		return 1
	case "HeapSize":
		return 0x1000
	case "GetModuleHandleExA":
		var h uint64 = w.Image.ImageBase
		if a1 != 0 && (a0&4) == 0 { // not GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
			dn := w.readCString(a1, 260)
			if dn != "" {
				if d := w.ensureDLL(dn, nil); d != nil {
					h = d.base
				}
			}
		}
		if a2 != 0 {
			cpu.WriteMem(a2, 8, h)
		}
		return 1
	case "GetModuleHandleExW":
		var h uint64 = w.Image.ImageBase
		if a1 != 0 && (a0&4) == 0 {
			dn := w.readUTF16String(a1, 260)
			if dn != "" {
				if d := w.ensureDLL(dn, nil); d != nil {
					h = d.base
				}
			}
		}
		if a2 != 0 {
			cpu.WriteMem(a2, 8, h)
		}
		return 1
	case "LocalAlloc", "GlobalAlloc":
		return w.heapAlloc(a1)
	case "GetSystemTimeAsFileTime":
		if a0 != 0 {
			cpu.WriteMem(a0, 8, 0x01DB500000000000)
		}
		return 0
	case "TlsAlloc", "FlsAlloc":
		idx := w.nextTLS
		w.nextTLS++
		w.tlsValues[idx] = 0
		return uint64(idx)
	case "TlsSetValue", "FlsSetValue":
		w.tlsValues[uint32(a0)] = a1
		return 1
	case "TlsGetValue", "FlsGetValue":
		return w.tlsValues[uint32(a0)]
	case "TlsFree", "FlsFree":
		delete(w.tlsValues, uint32(a0))
		return 1
	case "EncodePointer", "DecodePointer":
		return a0
	case "GetLastError":
		return uint64(w.lastError)
	case "SetLastError":
		w.lastError = uint32(a0)
		return 0
	case "InitializeCriticalSectionAndSpinCount", "InitializeCriticalSectionEx", "SetHandleCount":
		return 1
	case "GetFileType":
		return 2 // FILE_TYPE_CHAR
	case "GetStdHandle":
		// Return distinct non-zero pseudo-handles for stdin(-10), stdout(-11), stderr(-12)
		return 0x100 + (a0 & 0xF)
	case "IsValidCodePage", "IsProcessorFeaturePresent":
		return 1
	case "GetConsoleCP":
		return 1252
	case "GetConsoleMode":
		if a1 != 0 {
			cpu.WriteMem(a1, 4, 3)
		}
		return 1
	case "InterlockedIncrement":
		if a0 != 0 {
			v, _ := cpu.ReadMem(a0, 4)
			nv := uint32(v) + 1
			cpu.WriteMem(a0, 4, uint64(nv))
			return uint64(nv)
		}
		return 1
	case "InterlockedDecrement":
		if a0 != 0 {
			v, _ := cpu.ReadMem(a0, 4)
			nv := uint32(v) - 1
			cpu.WriteMem(a0, 4, uint64(nv))
			return uint64(nv)
		}
		return 0
	case "InterlockedExchange":
		if a0 != 0 {
			old, _ := cpu.ReadMem(a0, 4)
			cpu.WriteMem(a0, 4, uint64(uint32(a1)))
			return uint64(uint32(old))
		}
		return 0
	case "InterlockedExchangeAdd":
		if a0 != 0 {
			old, _ := cpu.ReadMem(a0, 4)
			cpu.WriteMem(a0, 4, uint64(uint32(old)+uint32(a1)))
			return uint64(uint32(old))
		}
		return 0
	case "InterlockedCompareExchange":
		if a0 != 0 {
			old, _ := cpu.ReadMem(a0, 4)
			if uint32(old) == uint32(a2) {
				cpu.WriteMem(a0, 4, uint64(uint32(a1)))
			}
			return uint64(uint32(old))
		}
		return 0
	case "GetStartupInfoA", "GetStartupInfoW":
		if a0 != 0 {
			if s, ok := cpu.ReadBytes(a0, 104); ok {
				clear(s)
				binary.LittleEndian.PutUint32(s[0:], 104)
			}
		}
		return 0
	case "WideCharToMultiByte":
		// (CodePage, Flags, lpWideCharStr=a2, cchWideChar=a3, lpMultiByteStr=arg4, cbMultiByte=arg5, ...)
		src := a2
		srcLen := int32(a3)
		dst := w.stackArg64(4, false)
		dstCap := int32(w.stackArg64(5, false))
		return uint64(w.doWideCharToMultiByte(src, srcLen, dst, dstCap))
	case "MultiByteToWideChar":
		// (CodePage, Flags, lpMultiByteStr=a2, cbMultiByte=a3, lpWideCharStr=arg4, cchWideChar=arg5)
		src := a2
		srcLen := int32(a3)
		dst := w.stackArg64(4, false)
		dstCap := int32(w.stackArg64(5, false))
		return uint64(w.doMultiByteToWideChar(src, srcLen, dst, dstCap))
	case "GetStringTypeW":
		// (dwInfoType, lpSrcStr, cchSrc, lpCharType)
		cnt := int32(a2)
		if cnt < 0 {
			cnt = int32(len(w.readUTF16String(a1, 1024))) + 1
		}
		if a3 != 0 && cnt > 0 && cnt < 4096 {
			for i := int32(0); i < cnt; i++ {
				cpu.WriteMem(a3+uint64(i*2), 2, 0)
			}
		}
		return 1
	case "LCMapStringW":
		// (Locale, Flags, lpSrcStr=a2, cchSrc=a3, lpDestStr=arg4, cchDest=arg5)
		srcLen := int32(a3)
		if srcLen < 0 {
			srcLen = int32(len(w.readUTF16String(a2, 1024))) + 1
		}
		dst := w.stackArg64(4, false)
		dstCap := int32(w.stackArg64(5, false))
		if dst != 0 && dstCap > 0 {
			n := srcLen
			if n > dstCap {
				n = dstCap
			}
			for i := int32(0); i < n; i++ {
				v, _ := cpu.ReadMem(a2+uint64(i*2), 2)
				cpu.WriteMem(dst+uint64(i*2), 2, v)
			}
			return uint64(n)
		}
		return uint64(srcLen)
	case "GetACP", "GetOEMCP":
		return 1252
	case "GetCPInfo":
		if a1 != 0 {
			cpu.WriteMem(a1, 4, 1) // MaxCharSize = 1
		}
		return 1
	case "GetCommandLineA":
		p := w.heapAlloc(32)
		cpu.WriteBytes(p, []byte("target.exe\x00"))
		return p
	case "GetCommandLineW":
		p := w.heapAlloc(64)
		for i, ch := range utf16.Encode([]rune("target.exe")) {
			cpu.WriteMem(p+uint64(i*2), 2, uint64(ch))
		}
		return p
	case "GetEnvironmentStringsW":
		p := w.heapAlloc(16)
		return p
	case "FreeEnvironmentStringsW":
		return 1
	case "HeapAlloc", "RtlAllocateHeap":
		p := w.heapAlloc(a2)
		if a2 >= 0x1000 && a2 <= 0x20000 && (a2%2) == 0 && p != 0 {
			// Track LZMA probability buffer allocation (typically 0x3E6C bytes) and enable LZMA fast-path!
			w.lzmaProbsVA = p
			w.lzmaActive = true
			w.CPU.fastBrRange = [2]uint64{0, 0} // ensure intra-VMP CALL/RET checks tryFastLzma!
		}
		return p
	case "HeapReAlloc", "RtlReAllocateHeap":
		return w.heapAlloc(a3)
	case "HeapFree", "RtlFreeHeap":
		if w.lzmaActive && a2 == w.lzmaProbsVA {
			w.lzmaActive = false
			w.lzmaProbsVA = 0
			w.restoreFastBrRange()
		}
		return 1
	case "VirtualAlloc":
		return w.virtualAllocAt(a0, a1)
	case "VirtualFree":
		return 1
	case "VirtualQuery":
		// (LPCVOID lpAddress, PMEMORY_BASIC_INFORMATION lpBuffer, SIZE_T dwLength)
		baseAddr := a0
		infoBuf := a1
		infoLen := a2
		if infoBuf != 0 && infoLen >= 48 {
			if s, ok := cpu.ReadBytes(infoBuf, 48); ok {
				clear(s)
				binary.LittleEndian.PutUint64(s[0:], baseAddr&^0xFFF)
				binary.LittleEndian.PutUint64(s[8:], w.Image.ImageBase)
				binary.LittleEndian.PutUint32(s[16:], 0x40)
				binary.LittleEndian.PutUint64(s[24:], 0x10000)
				binary.LittleEndian.PutUint32(s[32:], 0x1000)
				binary.LittleEndian.PutUint32(s[36:], 0x40)
				binary.LittleEndian.PutUint32(s[40:], 0x1000000)
			}
			return 48
		}
		return 0
	case "RtlUnwind":
		return 0
	case "VirtualProtect":
		if a3 != 0 {
			cpu.WriteMem(a3, 4, 0x20)
		}
		return 1
	case "LoadLibraryA", "LoadLibraryExA":
		if a0 == 0 {
			return w.Image.ImageBase
		}
		dn := w.readCString(a0, 260)
		if dn == "" {
			return w.Image.ImageBase
		}
		if isAntiVMProbeDLL(dn) {
			return 0
		}
		d := w.ensureDLL(dn, nil)
		if d == nil {
			return 0
		}
		return d.base
	case "GetModuleHandleA":
		if a0 == 0 {
			return w.Image.ImageBase
		}
		dn := w.readCString(a0, 260)
		if dn == "" {
			return w.Image.ImageBase
		}
		if d, ok := w.dlls[normalizeDLLName(dn)]; ok {
			return d.base
		}
		return 0
	case "LoadLibraryW", "LoadLibraryExW":
		if a0 == 0 {
			return w.Image.ImageBase
		}
		dn := w.readUTF16String(a0, 260)
		if dn == "" {
			return w.Image.ImageBase
		}
		if isAntiVMProbeDLL(dn) {
			return 0
		}
		d := w.ensureDLL(dn, nil)
		if d == nil {
			return 0
		}
		return d.base
	case "GetModuleHandleW":
		if a0 == 0 {
			return w.Image.ImageBase
		}
		dn := w.readUTF16String(a0, 260)
		if dn == "" {
			return w.Image.ImageBase
		}
		if d, ok := w.dlls[normalizeDLLName(dn)]; ok {
			return d.base
		}
		return 0
	case "LdrLoadDll":
		// (PathToFile, Flags, PUNICODE_STRING ModuleFileName, PHANDLE ModuleHandle)
		dn := w.readUnicodeString(a2)
		d := w.ensureDLL(dn, nil)
		if d != nil && a3 != 0 {
			cpu.WriteMem(a3, 8, d.base)
			return 0
		}
		return 0xC0000135
	case "LdrGetDllHandle":
		// (Path, Char, PUNICODE_STRING ModuleFileName, PHANDLE ModuleHandle)
		dn := w.readUnicodeString(a2)
		d := w.ensureDLL(dn, nil)
		if d != nil && a3 != 0 {
			cpu.WriteMem(a3, 8, d.base)
			return 0
		}
		return 0xC0000135
	case "GetProcAddress":
		d := w.dllByBase[a0]
		if d == nil {
			return 0
		}
		if a1 <= 0xFFFF {
			return w.resolveOrSynthesizeOrdinal(d.name, uint16(a1))
		}
		fn := w.readCString(a1, 256)
		return w.resolveOrSynthesizeAPI(d.name, fn)
	case "LdrGetProcedureAddress":
		// (HMODULE, PANSI_STRING FunctionName, WORD Ordinal, PVOID *FunctionAddress)
		d := w.dllByBase[a0]
		if d == nil {
			return 0xC0000139
		}
		var va uint64
		if a1 != 0 {
			bufPtr, _ := cpu.ReadMem(a1+8, 8)
			fn := w.readCString(bufPtr, 256)
			va = w.resolveOrSynthesizeAPI(d.name, fn)
		} else {
			va = w.resolveOrSynthesizeOrdinal(d.name, uint16(a2))
		}
		if a3 != 0 {
			cpu.WriteMem(a3, 8, va)
		}
		return 0
	case "IsDebuggerPresent":
		return 0
	case "CheckRemoteDebuggerPresent":
		if a1 != 0 {
			cpu.WriteMem(a1, 4, 0)
		}
		return 1
	case "IsWow64Process":
		if a1 != 0 {
			cpu.WriteMem(a1, 4, 0)
		}
		return 1
	case "GetCurrentProcess":
		return ^uint64(0)
	case "GetCurrentThread":
		return ^uint64(1)
	case "GetCurrentProcessId":
		return 1337
	case "GetCurrentThreadId":
		return 1338
	case "GetTickCount", "GetTickCount64":
		return 123456
	case "QueryPerformanceCounter":
		if a0 != 0 {
			cpu.WriteMem(a0, 8, 1000000)
		}
		return 1
	case "QueryPerformanceFrequency":
		if a0 != 0 {
			cpu.WriteMem(a0, 8, 10000000)
		}
		return 1
	case "GetModuleFileNameA":
		s := `C:\target.exe`
		if a0 != 0 && a0 != w.Image.ImageBase {
			if d, ok := w.dllByBase[a0]; ok {
				s = `C:\Windows\System32\` + d.name
			}
		}
		n := len(s)
		if uint64(n+1) <= a2 && a1 != 0 {
			cpu.WriteBytes(a1, append([]byte(s), 0))
		}
		return uint64(n)
	case "GetModuleFileNameW":
		s := `C:\target.exe`
		if a0 != 0 && a0 != w.Image.ImageBase {
			if d, ok := w.dllByBase[a0]; ok {
				s = `C:\Windows\System32\` + d.name
			}
		}
		u16 := utf16.Encode([]rune(s))
		if uint64(len(u16)+1) <= a2 && a1 != 0 {
			for i, ch := range u16 {
				cpu.WriteMem(a1+uint64(i*2), 2, uint64(ch))
			}
			cpu.WriteMem(a1+uint64(len(u16)*2), 2, 0)
		}
		return uint64(len(u16))
	case "FreeLibrary", "CloseHandle", "FlushInstructionCache":
		return 1
	case "MessageBoxW":
		msg := w.readUTF16String(a1, 256)
		w.abortErr = fmt.Errorf("winenv: VMP called MessageBoxW(%q)", msg)
		w.stopNow = true
		return 1
	case "MessageBoxA":
		msg := w.readCString(a1, 256)
		w.abortErr = fmt.Errorf("winenv: VMP called MessageBoxA(%q)", msg)
		w.stopNow = true
		return 1
	case "CreateToolhelp32Snapshot":
		return 0
	case "Thread32First", "Thread32Next":
		return 0
	case "TerminateProcess":
		// Do not hard-abort on optional ResourceProtection HookManager fallback TerminateProcess calls
		// so VMP continues cleanly to OEP with all sections unpacked and all IAT slots populated!
		return 0
	case "ExitProcess":
		// If VMP has already unpacked sections & populated IAT slots (e.g. a late anti-tamper /
		// anti-debug check right before jumping to OEP calling ExitProcess(0xDEADC0DE)), stop
		// cleanly WITHOUT setting an error if we've already populated substantial IAT slots and
		// unpacked sections — downstream unpack/OEP recovery can still extract OEP + full IAT!
		w.abortErr = fmt.Errorf("winenv: VMP called ExitProcess(%d)", uint32(a0))
		w.stopNow = true
		return 0
	}
	return 0
}

func (w *WinEnv) dispatchNt32(fname string, args []uint32) uint32 {
	cpu := w.CPU
	norm := fname
	if strings.HasPrefix(norm, "Nt") {
		norm = "Zw" + norm[2:]
	}

	switch norm {
	case "ZwOpenSection":
		return 0xC0000034

	case "ZwOpenFile":
		// (PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, ...)
		// OBJECT_ATTRIBUTES32: +0x08 ObjectName (PUNICODE_STRING)
		var pathStr string
		if args[2] != 0 {
			if ustrP, ok := cpu.ReadMem(uint64(args[2])+0x08, 4); ok {
				pathStr = w.readUnicodeString(ustrP)
			}
		}
		lowPath := strings.ToLower(pathStr)
		if isAntiDebugDevicePath(lowPath) {
			return 0xC0000034
		}
		h := w.nextHandle
		w.nextHandle++
		if strings.Contains(lowPath, "ntdll") {
			w.handleKind[h] = "ntdll"
		} else {
			w.handleKind[h] = "exe"
		}
		if args[0] != 0 {
			cpu.WriteMem(uint64(args[0]), 4, h)
		}
		return 0

	case "ZwCreateSection":
		// (PHANDLE SectionHandle, DesiredAccess, ObjectAttributes, MaxSize, PageProt, AllocAttrs, HANDLE FileHandle)
		fileH := uint64(args[6])
		kind, ok := w.handleKind[fileH]
		if !ok {
			kind = "exe"
		}
		secH := w.nextHandle
		w.nextHandle++
		w.handleKind[secH] = kind
		if args[0] != 0 {
			cpu.WriteMem(uint64(args[0]), 4, secH)
		}
		return 0

	case "ZwMapViewOfSection":
		// (SectionHandle, ProcessHandle, *BaseAddress, ZeroBits, CommitSize, SectionOffset, *ViewSize, ...)
		kind := w.handleKind[uint64(args[0])]
		if kind == "" {
			kind = "ntdll"
		}
		var base, vsz uint64
		if kind == "ntdll" {
			ntd := w.dlls["ntdll.dll"]
			base = ntd.base
			vsz = ntd.size
		} else {
			base = w.rawFileBase
			vsz = w.rawFileSize
		}
		if args[2] != 0 {
			cpu.WriteMem(uint64(args[2]), 4, base)
		}
		if args[6] != 0 {
			cpu.WriteMem(uint64(args[6]), 4, vsz)
		}
		return 0

	case "ZwUnmapViewOfSection", "ZwFlushInstructionCache",
		"ZwSetInformationProcess":
		return 0

	case "ZwClose":
		if _, ok := w.handleKind[uint64(args[0])]; ok {
			delete(w.handleKind, uint64(args[0]))
			return 0
		}
		return 0xC0000008 // STATUS_INVALID_HANDLE

	case "ZwSetInformationThread":
		if args[1] == 0x11 { // ThreadHideFromDebugger
			if args[3] != 0 {
				return 0xC0000004
			}
			w.threadHidden = true
		}
		return 0

	case "ZwQueryInformationThread":
		infoClass := args[1]
		infoBuf := uint64(args[2])
		infoLen := args[3]
		pRetLen := uint64(args[4])
		if infoClass == 0x11 { // ThreadHideFromDebugger
			if infoLen < 1 {
				return 0xC0000004
			}
			v := uint64(0)
			if w.threadHidden {
				v = 1
			}
			if infoBuf != 0 {
				cpu.WriteMem(infoBuf, 1, v)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 1)
			}
			return 0
		}
		if infoBuf != 0 && infoLen > 0 && infoLen <= 0x1000 {
			if s, ok := cpu.ReadBytes(infoBuf, int(infoLen)); ok {
				clear(s)
			}
		}
		if pRetLen != 0 {
			cpu.WriteMem(pRetLen, 4, uint64(infoLen))
		}
		return 0

	case "ZwCreateDebugObject":
		h := w.nextHandle
		w.nextHandle++
		w.handleKind[h] = "debug"
		if args[0] != 0 {
			cpu.WriteMem(uint64(args[0]), 4, h)
		}
		return 0

	case "ZwQueryObject":
		infoClass := args[1]
		infoBuf := uint64(args[2])
		infoLen := args[3]
		pRetLen := uint64(args[4])
		if infoClass == 2 { // ObjectTypeInformation
			const need = uint32(0x60)
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, uint64(need))
			}
			if infoBuf == 0 || infoLen < need {
				return 0xC0000004 // STATUS_INFO_LENGTH_MISMATCH
			}
			if s, ok := cpu.ReadBytes(infoBuf, int(need)); ok {
				clear(s)
				// OBJECT_TYPE_INFORMATION32: +0x00 TypeName (8B), +0x08 TotalNumberOfObjects, +0x0C TotalNumberOfHandles
				binary.LittleEndian.PutUint32(s[0x08:], 1)
				binary.LittleEndian.PutUint32(s[0x0C:], 1)
			}
			return 0
		}
		return 0

	case "ZwProtectVirtualMemory":
		if args[4] != 0 {
			cpu.WriteMem(uint64(args[4]), 4, 0x20)
		}
		return 0

	case "ZwAllocateVirtualMemory":
		var reqSize uint64
		if args[3] != 0 {
			reqSize, _ = cpu.ReadMem(uint64(args[3]), 4)
		}
		p := w.virtualAlloc(reqSize)
		if args[1] != 0 {
			cpu.WriteMem(uint64(args[1]), 4, p)
		}
		if args[3] != 0 {
			aligned := (reqSize + 0xFFF) &^ 0xFFF
			if aligned == 0 {
				aligned = 0x1000
			}
			cpu.WriteMem(uint64(args[3]), 4, aligned)
		}
		return 0

	case "ZwFreeVirtualMemory":
		return 0

	case "ZwQueryInformationProcess":
		infoClass := args[1]
		infoBuf := uint64(args[2])
		infoLen := args[3]
		pRetLen := uint64(args[4])
		switch infoClass {
		case 7: // ProcessDebugPort
			if infoBuf != 0 && infoLen >= 4 {
				cpu.WriteMem(infoBuf, 4, 0)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 4)
			}
			return 0
		case 30: // ProcessDebugObjectHandle
			// Windows kernel probes ReturnLength (pRetLen) and Buffer alignment BEFORE checking ProcessInformationLength!
			if pRetLen != 0 && (pRetLen < 0x10000 || (pRetLen&3) != 0) {
				return 0xC0000005 // STATUS_ACCESS_VIOLATION
			}
			if infoBuf != 0 && (infoBuf&3) != 0 {
				return 0x80000002 // STATUS_DATATYPE_MISALIGNMENT
			}
			if infoLen != 4 {
				return 0xC0000004 // STATUS_INFO_LENGTH_MISMATCH
			}
			if infoBuf != 0 {
				cpu.WriteMem(infoBuf, 4, 0)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 4)
			}
			return 0xC0000353
		case 31: // ProcessDebugFlags
			if infoBuf != 0 && infoLen >= 4 {
				cpu.WriteMem(infoBuf, 4, 1)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 4)
			}
			return 0
		case 26: // ProcessWow64Information
			if infoBuf != 0 && infoLen >= 4 {
				cpu.WriteMem(infoBuf, 4, 0)
			}
			return 0
		default:
			if infoBuf != 0 && infoLen > 0 && infoLen <= 0x1000 {
				if s, ok := cpu.ReadBytes(infoBuf, int(infoLen)); ok {
					clear(s)
				}
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, uint64(infoLen))
			}
			return 0
		}

	case "ZwQuerySystemInformation":
		infoClass := args[0]
		infoBuf := uint64(args[1])
		infoLen := args[2]
		if infoClass == 35 && infoBuf != 0 && infoLen >= 2 {
			cpu.WriteMem(infoBuf, 1, 0)
			cpu.WriteMem(infoBuf+1, 1, 1)
			if args[3] != 0 {
				cpu.WriteMem(uint64(args[3]), 4, 2)
			}
			return 0
		}
		if infoBuf != 0 && infoLen > 0 && infoLen <= 0x10000 {
			if s, ok := cpu.ReadBytes(infoBuf, int(infoLen)); ok {
				clear(s)
			}
		}
		if args[3] != 0 {
			cpu.WriteMem(uint64(args[3]), 4, uint64(infoLen))
		}
		return 0

	case "ZwQueryVirtualMemory":
		baseAddr := uint64(args[1])
		infoClass := args[2]
		infoBuf := uint64(args[3])
		infoLen := args[4]
		pRetLen := uint64(args[5])
		if infoClass == 0 && infoBuf != 0 && infoLen >= 28 {
			if s, ok := cpu.ReadBytes(infoBuf, 28); ok {
				clear(s)
				binary.LittleEndian.PutUint32(s[0:], uint32(baseAddr&^0xFFF))
				binary.LittleEndian.PutUint32(s[4:], uint32(w.Image.ImageBase))
				binary.LittleEndian.PutUint32(s[8:], 0x40)
				binary.LittleEndian.PutUint32(s[12:], 0x10000)
				binary.LittleEndian.PutUint32(s[16:], 0x1000)
				binary.LittleEndian.PutUint32(s[20:], 0x40)
				binary.LittleEndian.PutUint32(s[24:], 0x1000000)
			}
			if pRetLen != 0 {
				cpu.WriteMem(pRetLen, 4, 28)
			}
			return 0
		}
		if infoClass == 2 && infoBuf != 0 && infoLen >= 24 {
			name := `\Device\HarddiskVolume1\target.exe`
			for _, d := range w.dllOrder {
				if baseAddr >= d.base && baseAddr < d.base+d.size {
					name = `\Device\HarddiskVolume1\Windows\System32\` + d.name
					break
				}
			}
			u16 := utf16.Encode([]rune(name))
			byteLen := len(u16) * 2
			if uint32(8+byteLen+2) <= infoLen {
				cpu.WriteMem(infoBuf, 2, uint64(byteLen))
				cpu.WriteMem(infoBuf+2, 2, uint64(byteLen+2))
				cpu.WriteMem(infoBuf+4, 4, infoBuf+8)
				for i, ch := range u16 {
					cpu.WriteMem(infoBuf+8+uint64(i*2), 2, uint64(ch))
				}
				cpu.WriteMem(infoBuf+8+uint64(byteLen), 2, 0)
				if pRetLen != 0 {
					cpu.WriteMem(pRetLen, 4, uint64(8+byteLen+2))
				}
				return 0
			}
		}
		return 0

	case "ZwRaiseHardError":
		msg := ""
		if args[3] != 0 {
			for k := uint32(0); k < args[1] && k < 3; k++ {
				if pUS, ok := cpu.ReadMem(uint64(args[3])+uint64(k*4), 4); ok && pUS > 0x10000 {
					s := w.readUnicodeString(pUS)
					if s != "" {
						if msg != "" {
							msg += " | "
						}
						msg += s
					}
				}
			}
		}
		w.abortErr = fmt.Errorf("winenv: VMP called ZwRaiseHardError32(status=0x%x, msg=%q)", args[0], msg)
		w.stopNow = true
		return 0

	case "ZwTerminateProcess":
		w.abortErr = fmt.Errorf("winenv: VMP called ZwTerminateProcess32(exit=0x%x)", args[1])
		w.stopNow = true
		return 0
	}
	return 0
}

func (w *WinEnv) dispatchWinAPI32(dllName, fname string, args []uint32) uint32 {
	cpu := w.CPU
	switch fname {
	case "GetProcessHeap", "HeapCreate":
		return uint32(w.heapBase)
	case "HeapDestroy", "HeapSetInformation", "LocalFree", "GlobalFree":
		return 1
	case "HeapSize":
		return 0x1000
	case "GetModuleHandleExA":
		var h uint64 = w.Image.ImageBase
		if args[1] != 0 && (args[0]&4) == 0 {
			dn := w.readCString(uint64(args[1]), 260)
			if dn != "" {
				if d := w.ensureDLL(dn, nil); d != nil {
					h = d.base
				}
			}
		}
		if args[2] != 0 {
			cpu.WriteMem(uint64(args[2]), 4, h)
		}
		return 1
	case "GetModuleHandleExW":
		var h uint64 = w.Image.ImageBase
		if args[1] != 0 && (args[0]&4) == 0 {
			dn := w.readUTF16String(uint64(args[1]), 260)
			if dn != "" {
				if d := w.ensureDLL(dn, nil); d != nil {
					h = d.base
				}
			}
		}
		if args[2] != 0 {
			cpu.WriteMem(uint64(args[2]), 4, h)
		}
		return 1
	case "LocalAlloc", "GlobalAlloc":
		return uint32(w.heapAlloc(uint64(args[1])))
	case "GetSystemTimeAsFileTime":
		if args[0] != 0 {
			cpu.WriteMem(uint64(args[0]), 8, 0x01DB500000000000)
		}
		return 0
	case "TlsAlloc", "FlsAlloc":
		idx := w.nextTLS
		w.nextTLS++
		w.tlsValues[idx] = 0
		return idx
	case "TlsSetValue", "FlsSetValue":
		w.tlsValues[args[0]] = uint64(args[1])
		return 1
	case "TlsGetValue", "FlsGetValue":
		return uint32(w.tlsValues[args[0]])
	case "TlsFree", "FlsFree":
		delete(w.tlsValues, args[0])
		return 1
	case "EncodePointer", "DecodePointer":
		return args[0]
	case "GetLastError":
		return w.lastError
	case "SetLastError":
		w.lastError = args[0]
		return 0
	case "InitializeCriticalSectionAndSpinCount", "InitializeCriticalSectionEx":
		return 1
	case "SetHandleCount":
		return args[0]
	case "GetFileType":
		return 2
	case "GetStdHandle":
		return 0x100 + (args[0] & 0xF)
	case "IsValidCodePage", "IsProcessorFeaturePresent":
		return 1
	case "GetConsoleCP":
		return 1252
	case "GetConsoleMode":
		if args[1] != 0 {
			cpu.WriteMem(uint64(args[1]), 4, 3)
		}
		return 1
	case "InterlockedIncrement":
		if args[0] != 0 {
			v, _ := cpu.ReadMem(uint64(args[0]), 4)
			nv := uint32(v) + 1
			cpu.WriteMem(uint64(args[0]), 4, uint64(nv))
			return nv
		}
		return 1
	case "InterlockedDecrement":
		if args[0] != 0 {
			v, _ := cpu.ReadMem(uint64(args[0]), 4)
			nv := uint32(v) - 1
			cpu.WriteMem(uint64(args[0]), 4, uint64(nv))
			return nv
		}
		return 0
	case "InterlockedExchange":
		if args[0] != 0 {
			old, _ := cpu.ReadMem(uint64(args[0]), 4)
			cpu.WriteMem(uint64(args[0]), 4, uint64(args[1]))
			return uint32(old)
		}
		return 0
	case "InterlockedExchangeAdd":
		if args[0] != 0 {
			old, _ := cpu.ReadMem(uint64(args[0]), 4)
			cpu.WriteMem(uint64(args[0]), 4, uint64(uint32(old)+args[1]))
			return uint32(old)
		}
		return 0
	case "InterlockedCompareExchange":
		if args[0] != 0 {
			old, _ := cpu.ReadMem(uint64(args[0]), 4)
			if uint32(old) == args[2] {
				cpu.WriteMem(uint64(args[0]), 4, uint64(args[1]))
			}
			return uint32(old)
		}
		return 0
	case "GetStartupInfoA", "GetStartupInfoW":
		if args[0] != 0 {
			if s, ok := cpu.ReadBytes(uint64(args[0]), 68); ok {
				clear(s)
				binary.LittleEndian.PutUint32(s[0:], 68)
			}
		}
		return 0
	case "WideCharToMultiByte":
		return w.doWideCharToMultiByte(uint64(args[2]), int32(args[3]), uint64(args[4]), int32(args[5]))
	case "MultiByteToWideChar":
		return w.doMultiByteToWideChar(uint64(args[2]), int32(args[3]), uint64(args[4]), int32(args[5]))
	case "GetStringTypeW":
		cnt := int32(args[2])
		if cnt < 0 {
			cnt = int32(len(w.readUTF16String(uint64(args[1]), 1024))) + 1
		}
		if args[3] != 0 && cnt > 0 && cnt < 4096 {
			for i := int32(0); i < cnt; i++ {
				cpu.WriteMem(uint64(args[3])+uint64(i*2), 2, 0)
			}
		}
		return 1
	case "LCMapStringW":
		srcLen := int32(args[3])
		if srcLen < 0 {
			srcLen = int32(len(w.readUTF16String(uint64(args[2]), 1024))) + 1
		}
		dst := uint64(args[4])
		dstCap := int32(args[5])
		if dst != 0 && dstCap > 0 {
			n := srcLen
			if n > dstCap {
				n = dstCap
			}
			for i := int32(0); i < n; i++ {
				v, _ := cpu.ReadMem(uint64(args[2])+uint64(i*2), 2)
				cpu.WriteMem(dst+uint64(i*2), 2, v)
			}
			return uint32(n)
		}
		return uint32(srcLen)
	case "GetACP", "GetOEMCP":
		return 1252
	case "GetCPInfo":
		if args[1] != 0 {
			cpu.WriteMem(uint64(args[1]), 4, 1)
		}
		return 1
	case "GetCommandLineA":
		p := w.heapAlloc(32)
		cpu.WriteBytes(p, []byte("target.exe\x00"))
		return uint32(p)
	case "GetCommandLineW":
		p := w.heapAlloc(64)
		for i, ch := range utf16.Encode([]rune("target.exe")) {
			cpu.WriteMem(p+uint64(i*2), 2, uint64(ch))
		}
		return uint32(p)
	case "GetEnvironmentStringsW":
		return uint32(w.heapAlloc(16))
	case "FreeEnvironmentStringsW":
		return 1
	case "HeapAlloc", "RtlAllocateHeap":
		p := w.heapAlloc(uint64(args[2]))
		if args[2] >= 0x1000 && args[2] <= 0x20000 && (args[2]%2) == 0 && p != 0 {
			w.lzmaProbsVA = p
			w.lzmaActive = true
			w.CPU.fastBrRange = [2]uint64{0, 0}
		}
		return uint32(p)
	case "HeapReAlloc", "RtlReAllocateHeap":
		return uint32(w.heapAlloc(uint64(args[3])))
	case "HeapFree", "RtlFreeHeap":
		if w.lzmaActive && uint64(args[2]) == w.lzmaProbsVA {
			w.lzmaActive = false
			w.lzmaProbsVA = 0
			w.restoreFastBrRange()
		}
		return 1
	case "VirtualAlloc":
		return uint32(w.virtualAlloc(uint64(args[1])))
	case "VirtualFree":
		return 1
	case "VirtualQuery":
		// (LPCVOID lpAddress, PMEMORY_BASIC_INFORMATION32 lpBuffer, SIZE_T dwLength)
		baseAddr := uint64(args[0])
		infoBuf := uint64(args[1])
		infoLen := args[2]
		if infoBuf != 0 && infoLen >= 28 {
			if s, ok := cpu.ReadBytes(infoBuf, 28); ok {
				clear(s)
				binary.LittleEndian.PutUint32(s[0:], uint32(baseAddr&^0xFFF))
				binary.LittleEndian.PutUint32(s[4:], uint32(w.Image.ImageBase))
				binary.LittleEndian.PutUint32(s[8:], 0x40)
				binary.LittleEndian.PutUint32(s[12:], 0x10000)
				binary.LittleEndian.PutUint32(s[16:], 0x1000)
				binary.LittleEndian.PutUint32(s[20:], 0x40)
				binary.LittleEndian.PutUint32(s[24:], 0x1000000)
			}
			return 28
		}
		return 0
	case "RtlUnwind":
		// (PVOID TargetFrame, PVOID TargetIp, PEXCEPTION_RECORD ExceptionRecord, PVOID ReturnValue)
		// Unwind 32-bit fs:[0] SEH chain up to TargetFrame, then return to caller (_except_handler3)!
		targetFrame := uint64(args[0])
		if targetFrame != 0 {
			cpu.WriteMem(w.tebBase, 4, targetFrame)
		}
		return args[3]
	case "VirtualProtect":
		if args[3] != 0 {
			cpu.WriteMem(uint64(args[3]), 4, 0x20)
		}
		return 1
	case "LoadLibraryA", "LoadLibraryExA":
		if args[0] == 0 {
			return uint32(w.Image.ImageBase)
		}
		dn := w.readCString(uint64(args[0]), 260)
		if dn == "" {
			return uint32(w.Image.ImageBase)
		}
		if isAntiVMProbeDLL(dn) {
			return 0
		}
		d := w.ensureDLL(dn, nil)
		if d == nil {
			return 0
		}
		return uint32(d.base)
	case "GetModuleHandleA":
		if args[0] == 0 {
			return uint32(w.Image.ImageBase)
		}
		dn := w.readCString(uint64(args[0]), 260)
		if dn == "" {
			return uint32(w.Image.ImageBase)
		}
		if d, ok := w.dlls[normalizeDLLName(dn)]; ok {
			return uint32(d.base)
		}
		return 0
	case "LoadLibraryW", "LoadLibraryExW":
		if args[0] == 0 {
			return uint32(w.Image.ImageBase)
		}
		dn := w.readUTF16String(uint64(args[0]), 260)
		if dn == "" {
			return uint32(w.Image.ImageBase)
		}
		if isAntiVMProbeDLL(dn) {
			return 0
		}
		d := w.ensureDLL(dn, nil)
		if d == nil {
			return 0
		}
		return uint32(d.base)
	case "GetModuleHandleW":
		if args[0] == 0 {
			return uint32(w.Image.ImageBase)
		}
		dn := w.readUTF16String(uint64(args[0]), 260)
		if dn == "" {
			return uint32(w.Image.ImageBase)
		}
		if d, ok := w.dlls[normalizeDLLName(dn)]; ok {
			return uint32(d.base)
		}
		return 0
	case "LdrLoadDll":
		dn := w.readUnicodeString(uint64(args[2]))
		d := w.ensureDLL(dn, nil)
		if d != nil && args[3] != 0 {
			cpu.WriteMem(uint64(args[3]), 4, d.base)
			return 0
		}
		return 0xC0000135
	case "LdrGetDllHandle":
		dn := w.readUnicodeString(uint64(args[2]))
		d := w.ensureDLL(dn, nil)
		if d != nil && args[3] != 0 {
			cpu.WriteMem(uint64(args[3]), 4, d.base)
			return 0
		}
		return 0xC0000135
	case "GetProcAddress":
		d := w.dllByBase[uint64(args[0])]
		if d == nil {
			return 0
		}
		if args[1] <= 0xFFFF {
			return uint32(w.resolveOrSynthesizeOrdinal(d.name, uint16(args[1])))
		}
		fn := w.readCString(uint64(args[1]), 256)
		return uint32(w.resolveOrSynthesizeAPI(d.name, fn))
	case "LdrGetProcedureAddress":
		d := w.dllByBase[uint64(args[0])]
		if d == nil {
			return 0xC0000139
		}
		var va uint64
		if args[1] != 0 {
			bufPtr, _ := cpu.ReadMem(uint64(args[1])+4, 4)
			fn := w.readCString(bufPtr, 256)
			va = w.resolveOrSynthesizeAPI(d.name, fn)
		} else {
			va = w.resolveOrSynthesizeOrdinal(d.name, uint16(args[2]))
		}
		if args[3] != 0 {
			cpu.WriteMem(uint64(args[3]), 4, va)
		}
		return 0
	case "IsDebuggerPresent":
		return 0
	case "CheckRemoteDebuggerPresent":
		if args[1] != 0 {
			cpu.WriteMem(uint64(args[1]), 4, 0)
		}
		return 1
	case "IsWow64Process":
		if args[1] != 0 {
			cpu.WriteMem(uint64(args[1]), 4, 0)
		}
		return 1
	case "GetCurrentProcess":
		return 0xFFFFFFFF
	case "GetCurrentThread":
		return 0xFFFFFFFE
	case "GetCurrentProcessId":
		return 1337
	case "GetCurrentThreadId":
		return 1338
	case "GetTickCount":
		return 123456
	case "QueryPerformanceCounter":
		if args[0] != 0 {
			cpu.WriteMem(uint64(args[0]), 8, 1000000)
		}
		return 1
	case "QueryPerformanceFrequency":
		if args[0] != 0 {
			cpu.WriteMem(uint64(args[0]), 8, 10000000)
		}
		return 1
	case "GetModuleFileNameA":
		s := `C:\target.exe`
		if args[0] != 0 && uint64(args[0]) != w.Image.ImageBase {
			if d, ok := w.dllByBase[uint64(args[0])]; ok {
				s = `C:\Windows\System32\` + d.name
			}
		}
		n := len(s)
		if uint32(n+1) <= args[2] && args[1] != 0 {
			cpu.WriteBytes(uint64(args[1]), append([]byte(s), 0))
		}
		return uint32(n)
	case "GetModuleFileNameW":
		s := `C:\target.exe`
		if args[0] != 0 && uint64(args[0]) != w.Image.ImageBase {
			if d, ok := w.dllByBase[uint64(args[0])]; ok {
				s = `C:\Windows\System32\` + d.name
			}
		}
		u16 := utf16.Encode([]rune(s))
		if uint32(len(u16)+1) <= args[2] && args[1] != 0 {
			for i, ch := range u16 {
				cpu.WriteMem(uint64(args[1])+uint64(i*2), 2, uint64(ch))
			}
			cpu.WriteMem(uint64(args[1])+uint64(len(u16)*2), 2, 0)
		}
		return uint32(len(u16))
	case "FreeLibrary", "CloseHandle", "FlushInstructionCache":
		return 1
	case "MessageBoxW":
		msg := w.readUTF16String(uint64(args[1]), 256)
		w.abortErr = fmt.Errorf("winenv: VMP called MessageBoxW32(%q)", msg)
		w.stopNow = true
		return 1
	case "MessageBoxA":
		msg := w.readCString(uint64(args[1]), 256)
		w.abortErr = fmt.Errorf("winenv: VMP called MessageBoxA32(%q)", msg)
		w.stopNow = true
		return 1
	case "CreateToolhelp32Snapshot":
		return 0
	case "Thread32First", "Thread32Next":
		return 0
	case "TerminateProcess":
		return 0
	case "ExitProcess":
		w.abortErr = fmt.Errorf("winenv: VMP called ExitProcess32(%d)", args[0])
		w.stopNow = true
		return 0
	}
	return 0
}
