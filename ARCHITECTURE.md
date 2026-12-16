# VMPStatic Unified Go Package Architecture & Interface Contract

Module: `github.com/notsnakesilent/VMPStatic` (Go 1.24, pure native Go — zero CGo / zero Python / zero external binaries).

## Package Dependency DAG (Strictly Acyclic!)

```
        pe          (no internal deps)
         │
        x86         (imports: pe)
       / | \
 unpack iat devirt  (unpack imports: pe, x86, lzma)
       \ | /        (iat    imports: pe, x86, unpack)
        \|/         (devirt imports: pe, x86)
        main        (imports: pe, x86, unpack, iat, devirt)
```

---

## 1. Package `pe` (`/home/mye/VMPStatic/pe/`) — Owner: `core-pe`

Files: `pe/image.go`, `pe/vmp_detect.go`, `pe/rebuild.go`, `pe/pe_test.go`

### Exported Constants & Types
```go
package pe

const (
	DOSSignature  = 0x5A4D
	NTSignature   = 0x00004550
	PE32Magic     = 0x010B
	PE32PlusMagic = 0x020B

	DirExport     = 0
	DirImport     = 1
	DirResource   = 2
	DirException  = 3
	DirSecurity   = 4
	DirBaseReloc  = 5
	DirDebug      = 6
	DirTLS        = 9
	DirLoadConfig = 10
	DirBoundImp   = 11
	DirIAT        = 12
	DirDelayImp   = 13
	DirCLR        = 14

	SCN_CNT_CODE        = 0x00000020
	SCN_CNT_INIT_DATA   = 0x00000040
	SCN_CNT_UNINIT_DATA = 0x00000080
	SCN_MEM_EXECUTE     = 0x20000000
	SCN_MEM_READ        = 0x40000000
	SCN_MEM_WRITE       = 0x80000000

	DllCharDynamicBase = 0x0040
)

type DataDir struct {
	RVA  uint32
	Size uint32
}

type Section struct {
	Name            string
	VirtualSize     uint32
	VirtualAddress  uint32
	SizeOfRawData   uint32
	PointerToRawData uint32
	Characteristics uint32
}

type ImportEntry struct {
	DLL       string
	Name      string // empty if ByOrdinal
	Ordinal   uint16
	ByOrdinal bool
	Hint      uint16
	IATRVA    uint32 // FirstThunk RVA of this entry
	INTRVA    uint32 // OriginalFirstThunk RVA (0 if none)
}

type RelocFixup struct {
	RVA  uint32
	Type uint8 // 3 = IMAGE_REL_BASED_HIGHLOW (x86), 10 = IMAGE_REL_BASED_DIR64 (x64)
}

type VMPSectionInfo struct {
	VMPIndices     []int  // indices in Image.Sections belonging to VMP (section-name-agnostic!)
	OrigIndices    []int  // non-VMP original sections
	HasPacker      bool   // true if original sections have SizeOfRawData==0 or EP is in last VMP section with empty raw sections
	HasImportProt  bool   // true if outer PE Import Directory has <=2 imports per DLL and EP is in VMP section
	VMPCodeIdx     int    // index of first VMP code/thunk section (e.g. .vmp0 / .sec0), -1 if none
	VMPLoaderIdx   int    // index of last VMP section holding EP/packer, -1 if none
	VersionHint    string // e.g. "3.12+", "3.9-3.10", "3.x", "2.x"
}

type Image struct {
	Raw            []byte    // original raw input file bytes (preserved untouched for MemoryProtection!)
	Mem            []byte    // flat virtual-memory image of length SizeOfImage (index = RVA)
	Is64           bool
	Machine        uint16
	ImageBase      uint64
	EntryPoint     uint32    // AddressOfEntryPoint RVA
	SectionAlign   uint32
	FileAlign      uint32
	SizeOfImage    uint32
	SizeOfHeaders  uint32
	Subsystem      uint16
	DllChars       uint16
	PEOffset       uint32
	OptHeaderOff   uint32
	SecTableOff    uint32
	DataDirs       [16]DataDir
	Sections       []Section
	Imports        []ImportEntry // parsed from outer PE Import Directory
}
```

### Required Exported Functions on `pe`
```go
func Parse(raw []byte) (*Image, error)
func (img *Image) Clone() *Image
func (img *Image) AlignUp(v, align uint32) uint32
func (img *Image) PtrSize() int // 8 if Is64 else 4

// Flat-memory fast accessors (by RVA and by VA)
func (img *Image) RVAToOffset(rva uint32) (uint32, bool)
func (img *Image) SectionOfRVA(rva uint32) int // returns section index or -1
func (img *Image) SectionOfVA(va uint64) int
func (img *Image) InImage(va uint64) bool
func (img *Image) ReadBytesRVA(rva, n uint32) ([]byte, bool)
func (img *Image) ReadU8(va uint64) (uint8, bool)
func (img *Image) ReadU16(va uint64) (uint16, bool)
func (img *Image) ReadU32(va uint64) (uint32, bool)
func (img *Image) ReadU64(va uint64) (uint64, bool)
func (img *Image) WriteBytesRVA(rva uint32, b []byte) bool
func (img *Image) WriteU8(va uint64, v uint8) bool
func (img *Image) WriteU16(va uint64, v uint16) bool
func (img *Image) WriteU32(va uint64, v uint32) bool
func (img *Image) WriteU64(va uint64, v uint64) bool
func (img *Image) ReadCStringRVA(rva uint32, maxLen int) (string, bool)

// Section & PE mutation helpers
func (img *Image) AppendSection(name string, data []byte, chars uint32) (rva uint32, secIdx int)
func (img *Image) ParseImports() []ImportEntry
func (img *Image) ClassifyVMP() VMPSectionInfo

// Clean PE Serialization & Reloc helpers
type RebuildOptions struct {
	StripVMPIndices []int        // section indices to drop (empty = keep all)
	AddRelocs       []RelocFixup // additional base relocations to merge into .reloc (critical for x86!)
	ClearDynamicBaseIfNoReloc bool
}
func (img *Image) Serialize(opts RebuildOptions) ([]byte, error)
```
**Key `pe.Image.Serialize` requirements:**
- Updates `AddressOfEntryPoint = img.EntryPoint`, all 16 `DataDirs`, `NumberOfSections`, `SizeOfImage` (aligned to `SectionAlign`), `DllCharacteristics`, zeroes `CheckSum`, clears `DirBoundImp` and `DirSecurity`.
- Repacks sections cleanly on disk aligned to `FileAlign` (default `0x200`) with exact `PointerToRawData` and `SizeOfRawData` (trimming trailing zeros ONLY for uninitialized data if needed, or keeping full section `Mem` slice aligned to `FileAlign`), ensuring `SizeOfHeaders` accommodates the updated section table.
- If `AddRelocs` is non-empty: merges existing `DirBaseReloc` entries (if present and valid) + `AddRelocs`, deduplicates & sorts by page RVA, writes into `.reloc` (or appends `.reloc` if absent/too small), updates `DataDirs[DirBaseReloc]`. If `ClearDynamicBaseIfNoReloc` is true and no valid `.reloc` exists, clears `DllCharDynamicBase (0x0040)`.
- Preserves `DirResource`, `DirException` (`.pdata`), `DirTLS`, `DirLoadConfig` when not invalidated.

---

## 2. Package `x86` (`/home/mye/VMPStatic/x86/`) — Owner: `core-x86`

Files: `x86/inst.go`, `x86/decode.go`, `x86/cpu.go`, `x86/winenv.go`, `x86/x86_test.go`

### Design Goals
- **Blazingly fast, zero-alloc hot path**: custom flat-table x86/x64 decoder returning a compact value struct `Inst` (no heap allocations), backed by an RVA decode cache `DecodeCache`.
- Handles VMP 3.12 quirks natively:
  - Undocumented `SAL /6` (`C0/C1/D0/D1/D2/D3` reg=6, including `66` 16-bit prefix!)
  - `REX.X=1` with `SIB.index=4` (`RIZ`, zero index) with **properly sign-extended** `disp32`
  - All VMP prefixes: `66`, `67`, `F0` (LOCK), `F2`, `F3`, `26/2E/36/3E/64/65` (FS/GS segment), `40..4F` (REX)
  - All integer ALU, shifts/rotates (`SHL/SHR/SAR/ROL/ROR/RCL/RCR/SHLD/SHRD`), bit ops (`BT/BTS/BTR/BTC/BSF/BSR/BSWAP/POPCNT`), multiply/divide (`MUL/IMUL/DIV/IDIV`), moves (`MOV/MOVZX/MOVSX/MOVSXD/XCHG/CMPXCHG/XADD/LEA/CMOVcc/SETcc/CWD/CDQ/CQO/CBW/CWDE/CDQE`), stack (`PUSH/POP/PUSHF/POPF/PUSHAD/POPAD/LEAVE/ENTER`), string ops (`MOVS/STOS/LODS/SCAS/CMPS` with `REP/REPE/REPNE`), control flow (`JMP/Jcc/CALL/RET/RETF/LOOP/LOOPE/LOOPNE/JRCXZ`), flags (`CLC/STC/CMC/CLD/STD/LAHF/SAHF`), system/misc (`CPUID/RDTSC/INT3/NOP/UD2/PAUSE/XGETBV/SYSCALL/SYSENTER/INT/LFENCE/SFENCE/MFENCE/PREFETCH/FNOP/WAIT/SSE movdqu/movaps/movups/pxor/pcmpeqb/pmovmskb/movd/movq` stubs so Go/MSVC/VMP code never trips on an instruction).

### Exported Types & API
```go
package x86

// Canonical 64-bit GPR indices
const (
	RAX = 0; RCX = 1; RDX = 2; RBX = 3
	RSP = 4; RBP = 5; RSI = 6; RDI = 7
	R8  = 8; R9  = 9; R10 = 10; R11 = 11
	R12 = 12; R13 = 13; R14 = 14; R15 = 15
	RegNone = 0xFF
)

// Sub-register encoding: high-byte regs AH=16, CH=17, DH=18, BH=19
const (
	AH = 16; CH = 17; DH = 18; BH = 19
)

// Segment overrides
const (
	SegNone = 0; SegES = 1; SegCS = 2; SegSS = 3; SegDS = 4; SegFS = 5; SegGS = 6
)

type OpKind uint16
// (OpInvalid, OpNOP, OpMOV, OpMOVZX, OpMOVSX, OpMOVSXD, OpLEA, OpXCHG, OpXADD, OpCMPXCHG,
//  OpADD, OpADC, OpSUB, OpSBB, OpAND, OpOR, OpXOR, OpCMP, OpTEST, OpNOT, OpNEG, OpINC, OpDEC,
//  OpSHL, OpSHR, OpSAR, OpROL, OpROR, OpRCL, OpRCR, OpSHLD, OpSHRD,
//  OpMUL, OpIMUL, OpDIV, OpIDIV, OpCBW, OpCWDE, OpCDQE, OpCWD, OpCDQ, OpCQO,
//  OpBT, OpBTS, OpBTR, OpBTC, OpBSF, OpBSR, OpBSWAP,
//  OpPUSH, OpPOP, OpPUSHF, OpPOPF, OpPUSHAD, OpPOPAD, OpLEAVE,
//  OpJMP, OpJCC, OpCALL, OpRET, OpLOOP, OpLOOPE, OpLOOPNE, OpJRCXZ,
//  OpCMOVCC, OpSETCC, OpCLC, OpSTC, OpCMC, OpCLD, OpSTD, OpLAHF, OpSAHF,
//  OpMOVS, OpSTOS, OpLODS, OpSCAS, OpCMPS,
//  OpCPUID, OpRDTSC, OpINT, OpINT3, OpSYSCALL, OpUD2, OpFENCE, ...)

type OperKind uint8
const (
	OperNone OperKind = iota
	OperReg           // Reg (0..15 or AH..BH), Size (1,2,4,8)
	OperImm           // Imm (sign-extended int64 / uint64), Size
	OperMem           // Base (0..15 or RegNone), Index (0..15 or RegNone), Scale (1,2,4,8), Disp (int64), RIPRel bool, Seg uint8, Size
	OperRel           // Relative branch/call target: pc + Len + Disp
)

type Operand struct {
	Kind   OperKind
	Reg    uint8
	Base   uint8
	Index  uint8
	Scale  uint8
	Seg    uint8
	Size   uint8 // 1, 2, 4, 8
	RIPRel bool
	Disp   int64
	Imm    uint64
}

type Inst struct {
	Op      OpKind
	CC      uint8   // condition code 0..15 for Jcc/CMOVcc/SETcc
	Len     uint8
	OpSize  uint8   // effective operand size (1,2,4,8)
	AddrSize uint8  // 4 or 8
	Rep     uint8   // 0=none, 1=REPE/REP, 2=REPNE
	Lock    bool
	NumOps  uint8
	Ops     [3]Operand
}

// Zero-alloc decoder
func Decode(code []byte, is64 bool) Inst
func (ins Inst) String(pc uint64) string

// Fast cache keyed by VA for a PE image
type DecodeCache struct { ... }
func NewDecodeCache(img *pe.Image) *DecodeCache
func (c *DecodeCache) DecodeAt(va uint64) (Inst, bool)
func (c *DecodeCache) InvalidateAll()
```

### Concrete CPU & Flat Memory (`x86/cpu.go`)
```go
type MemRegion struct {
	Base uint64
	Data []byte
	RO   bool
}

type CPU struct {
	Is64    bool
	Regs    [16]uint64
	XMM     [16][2]uint64
	RIP     uint64
	Flags   uint64 // RFLAGS (bit 0=CF, 2=PF, 4=AF, 6=ZF, 7=SF, 10=DF, 11=OF)
	FSBase  uint64
	GSBase  uint64
	Steps   uint64

	// Fast memory regions (flat slices — checked linearly, image+stack first!)
	ImgBase uint64
	ImgMem  []byte // alias or copy of PE image Mem
	StackBase uint64
	StackMem  []byte
	Extra   []MemRegion

	Cache   *DecodeCache
	// Optional fast hooks (nil when unused — single nil check in Step!)
	OnBranch    func(cpu *CPU, ins Inst, target uint64) bool // return true if handled
	OnExternal  func(cpu *CPU, target uint64) bool           // called on JMP/CALL/RET outside ImgBase..ImgEnd
	OnMemWrite  func(cpu *CPU, addr uint64, size uint8, val uint64)
	OnMemRead   func(cpu *CPU, addr uint64, size uint8) (uint64, bool) // optional override
	OnStep      func(cpu *CPU, pc uint64, ins Inst) bool     // return false to stop Run()
}

func NewCPU(img *pe.Image, cloneImage bool) *CPU
func (c *CPU) AddRegion(base uint64, data []byte, ro bool)
func (c *CPU) ReadMem(addr uint64, size uint8) (uint64, bool)
func (c *CPU) WriteMem(addr uint64, size uint8, val uint64) bool
func (c *CPU) ReadBytes(addr uint64, n int) ([]byte, bool)
func (c *CPU) WriteBytes(addr uint64, data []byte) bool
func (c *CPU) ReadReg(reg uint8, size uint8) uint64
func (c *CPU) WriteReg(reg uint8, size uint8, val uint64)
func (c *CPU) EvalCC(cc uint8) bool
func (c *CPU) CalcEA(op Operand, nextPC uint64) uint64
func (c *CPU) Step() (Inst, error)
func (c *CPU) Run(maxSteps uint64) (uint64, error)
```

### Synthetic Windows Environment for VMP Loader Emulation (`x86/winenv.go`)
Used by `unpack` and `iat` to run VMP 3.12's EP loader completely statically (zero Windows/Wine execution!) to OEP in < 400ms:
```go
type ResolvedAPI struct {
	DLL       string
	Name      string // empty if Ordinal
	Ordinal   uint16
	ByOrdinal bool
	StubVA    uint64
}

type WinEnv struct {
	CPU          *CPU
	Image        *pe.Image
	HeapCursor   uint64
	OEP          uint32             // recovered OEP RVA when execution leaves VMP section into original code!
	ReachedOEP   bool
	StubToAPI    map[uint64]ResolvedAPI // synthetic API stub VA -> DLL!API
	APIToStub    map[string]uint64      // "kernel32.dll!VirtualAlloc" (lowercased dll) -> StubVA
	// Tracked writes during EP loader execution:
	WrittenSlots map[uint32]uint64      // RVA inside image written with a pointer-like value (or encrypted slot)
	UnpackedSecs map[int]bool           // section indices written during EP execution
	VMPInfo      pe.VMPSectionInfo
}

func NewWinEnv(img *pe.Image) *WinEnv
// Runs EP loader statically until OEP (leaving VMP sections into original code) or maxSteps.
// Implements:
// - Minimal PEB/TEB/LDR_DATA (with ProcessHeap, BeingDebugged=0, NtGlobalFlag=0, InLoad/Memory/InitOrderModuleList)
// - Synthetic PE images for ntdll.dll (real export table w/ ~265 Zw* stubs + Nt* aliases + Rtl*), kernel32.dll, kernelbase.dll, plus ON-DEMAND synthetic DLLs for every DLL in outer PE imports or loaded via LdrLoadDll/LoadLibraryA/W!
// - Fast stub handlers: VirtualAlloc/VirtualProtect/VirtualFree/HeapAlloc/HeapFree/GetProcessHeap/GetModuleHandleA/W/LoadLibraryA/W/GetProcAddress/LdrLoadDll/LdrGetProcedureAddress/ZwAllocateVirtualMemory/ZwProtectVirtualMemory/ZwFreeVirtualMemory/ZwQueryVirtualMemory/ZwQuerySystemInformation/ZwQueryInformationProcess/ZwSetInformationThread/ZwOpenFile/ZwCreateSection/ZwMapViewOfSection (maps img.Raw + writes *ViewSize for MemoryProtection!)/ZwUnmapViewOfSection/ZwClose/GetSystemInfo/GetVersionEx/IsDebuggerPresent/CheckRemoteDebuggerPresent/Sleep/GetTickCount/QueryPerformanceCounter/InitializeCriticalSection/EnterCriticalSection/LeaveCriticalSection/TlsAlloc/TlsGetValue/TlsSetValue/FlsAlloc.
// - Pre-populates outer PE IAT with synthetic API stub addresses before running EP!
func (w *WinEnv) RunToOEP(maxSteps uint64) error
func (w *WinEnv) LookupStub(va uint64) (ResolvedAPI, bool)
```

---

## 3. Package `unpack` (`/home/mye/VMPStatic/unpack/`) — Owner: `core-unpack`

Files: `unpack/detect.go`, `unpack/legacy.go`, `unpack/vmp312.go`, `unpack/unpack.go`, `unpack/unpack_test.go`

### Exported Types & API
```go
package unpack

type Options struct {
	MaxEPSteps uint64 // default 80_000_000
	Verbose    bool
}

type Result struct {
	Image       *pe.Image          // unpacked in-memory PE image (Img.Mem has decompressed sections & Img.EntryPoint = OEP if recovered)
	VMPInfo     pe.VMPSectionInfo
	Version     string             // detected version (e.g. "3.12", "3.9-3.10", "3.x", "2.x")
	WasPacked   bool
	Method      string             // "legacy", "v39", "v312-arx", "v312-ep", "none"
	OEP         uint32             // recovered OEP RVA (0 if not recovered)
	WinEnv      *x86.WinEnv        // non-nil if EP loader ran (reused directly by `iat` package so we NEVER run EP twice!)
	DecompSecs  []int              // indices of decompressed sections
}

func Unpack(img *pe.Image, opts Options) (*Result, error)
// Also expose VMP 3.12 ARX stream cipher helper for tests & iat package:
type ARXState struct { A, B uint32 }
func (s *ARXState) Next() uint32
```
**CRITICAL Optimization**: Notice `Result.WinEnv`! When a binary is Packed OR Import-Protected in VMP 3.12, running `WinEnv.RunToOEP` **once** simultaneously:
1. Decompresses all packed sections (with optional native Go LZMA acceleration or direct execution),
2. Restores Case A `IAT_COPY_INFO` copies & Case B `IMPORT_INFO` encrypted slots in `.vmp0` AND direct plaintext slots in `.data`,
3. Passes `MemoryProtection` & `ResourceProtection` cleanly,
4. Recovers exact `OEP`!
And passing `Result.WinEnv` straight into `iat.Fix(...)` avoids ever emulating EP twice!

---

## 4. Package `iat` (`/home/mye/VMPStatic/iat/`) — Owners: `iat-table`, `iat-thunks`, `iat-rebuild`

Files:
- `iat/types.go` + `iat/table.go` (Owner: `iat-table`)
- `iat/thunks.go` (Owner: `iat-thunks`)
- `iat/rebuild.go` + `iat/iat_test.go` (Owner: `iat-rebuild`)

### Exported Types & API
```go
package iat

type SiteKind uint8
const (
	SiteCall SiteKind = iota // CALL [IAT]  (FF 15)
	SiteJmp                  // JMP  [IAT]  (FF 25)
	SiteMov                  // MOV reg, [IAT] (48 8B / 8B / A1)
)

type ResolvedSite struct {
	SiteRVA   uint32          // exact start of original 6-7 byte instruction in .text
	SiteLen   uint8           // 5, 6, or 7
	Kind      SiteKind
	DstReg    uint8           // valid when Kind == SiteMov (0..15)
	ThunkRVA  uint32          // target thunk RVA in .vmp*
	API       x86.ResolvedAPI // resolved DLL + Name/Ordinal
}

type DirectSlot struct {
	SlotRVA uint32          // RVA in original section (.rdata/.idata/.data) holding direct API pointer
	API     x86.ResolvedAPI
}

type TableResult struct {
	WinEnv       *x86.WinEnv
	DirectSlots  []DirectSlot              // Case A IAT_COPY_INFO slots OR Go/MSVC direct plaintext pointers in original sections
	VMPSlots     map[uint32]x86.ResolvedAPI // populated encrypted/plain slots inside VMP sections (optional diagnostic)
	OEP          uint32
	IsCaseA      bool // Packed without ImportProtection (outer PE Import Dir has all imports)
	IsCaseB      bool // ImportProtection enabled (outer PE Import Dir stripped to decoys)
}

type FixOptions struct {
	Workers  int
	StripVMP bool // if true and no live .text->VMP refs remain, record VMP sections for stripping
	Verbose  bool
}

type FixResult struct {
	Fixed          bool
	OEP            uint32
	TotalImports   int
	DLLCount       int
	PatchedSites   int
	DirectSlots    int
	UnresolvedSites int
	Imports        []pe.ImportEntry
	AddedRelocs    []pe.RelocFixup
	CanStripVMP    bool // true iff zero non-IAT live references from original code into VMP sections remain
	IATSectionRVA  uint32
	IDTRVA         uint32
}

// iat/table.go (Owner: iat-table)
// Runs or reuses WinEnv to ensure EP loader has populated all IAT / VMP import slots,
// classifies Case A vs Case B, extracts all DirectSlots in original sections (scanning original image for StubToAPI hits!),
// and recovers exact OEP.
func ResolveImportTable(img *pe.Image, env *x86.WinEnv, vmpInfo pe.VMPSectionInfo, maxSteps uint64) (*TableResult, error)

// iat/thunks.go (Owner: iat-thunks)
// Parallel scanner over all original executable sections finding every E8 rel32 into VMP sections,
// micro-emulating each thunk concretely against WinEnv's populated memory, classifying SiteCall/SiteJmp/SiteMov (+ DstReg),
// determining exact SiteRVA & SiteLen (checking prefix push/pop/mov junk patterns), and returning all ResolvedSites.
func ResolveImportThunks(img *pe.Image, env *x86.WinEnv, vmpInfo pe.VMPSectionInfo, workers int) ([]ResolvedSite, int, error)

// iat/rebuild.go (Owner: iat-rebuild)
// Orchestrates ResolveImportTable + ResolveImportThunks, builds clean .vmpiat section (IDT + INT + Hint/Name + DLL strings + new IAT for thunk-only APIs, while preserving in-place FirstThunk RVAs for DirectSlots where contiguous or rebuilding clean unified IAT!),
// patches all .text CALL/JMP/MOV sites (x64 RIP-relative & x86 absolute + RelocFixup entries!),
// updates DataDirs[DirImport] & DataDirs[DirIAT], sets img.EntryPoint = OEP, and detects whether VMP sections can be stripped cleanly.
func Fix(img *pe.Image, unpackRes *unpack.Result, opts FixOptions) (*FixResult, error)
```

---

## 5. Package `devirt` (`/home/mye/VMPStatic/devirt/`) — Owners: `devirt-lift`, `devirt-cfg`, `devirt-codegen`

Files:
- `devirt/types.go`, `devirt/discover.go`, `devirt/expr.go`, `devirt/vm_exec.go`, `devirt/lut_synth.go` (Owner: `devirt-lift`)
- `devirt/ir.go`, `devirt/cfg_lifter.go`, `devirt/ir_opt.go`, `devirt/report.go` (Owner: `devirt-cfg`)
- `devirt/codegen_x64.go`, `devirt/codegen_x86.go`, `devirt/patch_pe.go`, `devirt/devirt.go`, `devirt/devirt_test.go` (Owner: `devirt-codegen`)

### Exported Types & API
```go
package devirt

type FuncKind uint8
const (
	KindUnknown  FuncKind = iota
	KindVirt              // Virtualization [V]
	KindMut               // Mutation [M]
	KindUltra             // Ultra [U]
)

func (k FuncKind) String() string // "VIRT", "MUT", "ULTRA"

type CandidateFunc struct {
	EntryRVA     uint32
	VMPTargetRVA uint32
	Kind         FuncKind
	Name         string // optional symbol/auto name like "sub_140001000"
}

// Arena-allocated Expression DAG (devirt/expr.go)
type ExprID uint32
const ExprInvalid ExprID = 0

type ExprOp uint8
// EConst, ERegIn, EStackIn, EAdd, ESub, EMul, EIMul, EUDiv, ESDiv, EAnd, EOr, EXor, ENot, ENeg,
// EShl, EShr, ESar, ERol, ERor, EZExt, ESExt, ETrunc, ECmp, ESelect, ELoad, ECallRet

type Expr struct {
	Op    ExprOp
	Width uint8   // 8, 16, 32, 64
	Aux   uint8   // Reg index for ERegIn, CC for ECmp, Seg for ELoad
	A, B, C ExprID
	Imm   uint64  // constant or stack offset
}

type ExprArena struct { ... }
func NewExprArena() *ExprArena
func (a *ExprArena) Const(w uint8, v uint64) ExprID
func (a *ExprArena) RegIn(w uint8, reg uint8) ExprID
func (a *ExprArena) StackIn(w uint8, off int64) ExprID
func (a *ExprArena) Bin(op ExprOp, w uint8, x, y ExprID) ExprID
func (a *ExprArena) Un(op ExprOp, w uint8, x ExprID) ExprID
func (a *ExprArena) Select(w uint8, cond, t, f ExprID) ExprID
func (a *ExprArena) Load(w uint8, addr ExprID, seg uint8) ExprID
func (a *ExprArena) Cmp(cc uint8, w uint8, x, y ExprID) ExprID
func (a *ExprArena) Get(id ExprID) Expr
func (a *ExprArena) Eval(id ExprID, env map[ExprID]uint64) uint64
func (a *ExprArena) Format(id ExprID) string

// Möbius LUT Synthesis Cache (shared safely across goroutines via sync.RWMutex)
type LUTCache struct { ... }
func NewLUTCache() *LUTCache

// SSA VMIL CFG Representation (devirt/ir.go)
type IRFunc struct {
	EntryRVA    uint32
	Kind        FuncKind
	Is64        bool
	Arena       *ExprArena
	Blocks      []*IRBlock
	Complete    bool   // true iff 100% of reachable blocks lifted with 0 unknown/unsafe ops
	Diag        string // diagnostic reason if Complete == false
	HandlerCount int
	LUTSynthCount int
}

type IRStmtKind uint8
const (
	StmtAssign IRStmtKind = iota // Dst = Val
	StmtStore                    // [Addr] = Val (size Width, seg Seg)
	StmtCall                     // Call TargetVA (or Indirect ExprID), side effects on caller-saved regs
)

type IRStmt struct {
	Kind     IRStmtKind
	DstReg   uint8  // architectural register or virtual slot
	DstSlot  int32  // >=0 for virtual temp, -1 for native reg
	Addr     ExprID
	Val      ExprID
	Width    uint8
	Seg      uint8
	TargetVA uint64
}

type TermKind uint8
const (
	TermJmp TermKind = iota
	TermBr           // if Cond then TrueBB else FalseBB
	TermRet          // return RetVal (RAX/EAX) + modified regs + StackPop
	TermIndirect     // unresolved indirect jump (marks Complete=false)
)

type IRBlock struct {
	ID       int
	KeyVIP   uint64
	Stmts    []IRStmt
	OutRegs  [16]ExprID // final register expressions at block exit (ExprInvalid = unchanged)
	Term     TermKind
	Cond     ExprID
	TrueBB   int
	FalseBB  int
	StackPop uint16
}

// Entry discovery (devirt/discover.go)
func Discover(img *pe.Image, vmpInfo pe.VMPSectionInfo, filterRVAs []uint32) []CandidateFunc

// CFG Lifting & Optimization (devirt/cfg_lifter.go, ir_opt.go, report.go)
func LiftFunction(img *pe.Image, cand CandidateFunc, cache *LUTCache) (*IRFunc, error)
func Optimize(fn *IRFunc)
func FormatReport(funcs []*IRFunc, img *pe.Image) string
func FormatAsm(fn *IRFunc, code []byte, baseVA uint64) string

// Native Codegen, Self-Check & PE Patching (devirt/codegen_x64.go, codegen_x86.go, patch_pe.go, devirt.go)
type CompiledFunc struct {
	IR       *IRFunc
	Code     []byte
	Verified bool   // passed 5-input randomized concrete equivalence check!
	VerifyMsg string
	DevirtRVA uint32
	Patched  bool
}

type Options struct {
	EnablePatch bool     // emit .devirt section & patch verified functions
	FilterRVAs  []uint32 // optional specific RVAs
	Workers     int
	Verbose     bool
}

type Result struct {
	Discovered int
	Lifted     int
	Complete   int
	Verified   int
	Patched    int
	DevirtSecRVA uint32
	Funcs      []*CompiledFunc
	ReportText string
}

func Run(img *pe.Image, vmpInfo pe.VMPSectionInfo, opts Options) (*Result, error)
```

---

## 6. CLI Interface (`main.go`) — Owner: `devirt-codegen` (coordinating with `core-unpack` & `iat-rebuild`)

Preserve 100% backward compatibility with existing usage `vmpstatic <input.exe> [output.exe]` while enabling the full pipeline:
- Default behavior (`vmpstatic packed.exe unpacked.exe`):
  1. Parse PE (`pe.Parse`) & classify VMP (`img.ClassifyVMP`).
  2. Unpack (`unpack.Unpack`) if packed (or preserve image if not packed).
  3. Auto IAT Fix + OEP Recovery (`iat.Fix`) **enabled by default** (disable with `--no-iat`).
  4. Auto Devirtualizer (`devirt.Run`) when `--devirt` or `--devirt-dump <file>` or `--devirt-asm` is specified.
  5. Serialize clean PE (`img.Serialize`) with automatic `.vmp*` stripping when safe (or `--keep-vmp` to retain `.vmp*`, `--strip-vmp` to force strip).
- Flags:
  - `--no-iat` — skip automatic IAT/OEP repair
  - `--devirt` — enable static auto-devirtualization & de-mutation (emits `.devirt` section + patches verified entries)
  - `--devirt-dump <path>` — write lifted VMIL & simplified disassembly report to file (`-` for stdout)
  - `--devirt-asm` — print recompiled native disassembly for devirtualized functions
  - `--devirt-funcs <hex,hex,...>` — comma-separated function RVAs to target
  - `--keep-vmp` / `--strip-vmp` — control VMP section retention
  - `--workers <N>` — parallel workers (default `runtime.NumCPU()`)
  - `-v` / `--verbose` — detailed pipeline logs & timings
