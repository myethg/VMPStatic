package iat

import (
	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

// SiteKind classifies a protected import instruction site in original code.
type SiteKind uint8

const (
	SiteCall SiteKind = iota // CALL [IAT]  (FF 15)
	SiteJmp                  // JMP  [IAT]  (FF 25)
	SiteMov                  // MOV reg, [IAT] (48 8B / 8B / A1)
)

func (k SiteKind) String() string {
	switch k {
	case SiteCall:
		return "CALL"
	case SiteJmp:
		return "JMP"
	case SiteMov:
		return "MOV"
	default:
		return "UNKNOWN"
	}
}

// ResolvedSite describes a single recovered protected import reference in original code.
type ResolvedSite struct {
	SiteRVA  uint32          // exact start of original 6-7 byte instruction in .text
	SiteLen  uint8           // 5, 6, or 7
	Kind     SiteKind
	DstReg   uint8           // valid when Kind == SiteMov (0..15)
	ThunkRVA uint32          // target thunk RVA in .vmp*
	API      x86.ResolvedAPI // resolved DLL + Name/Ordinal
}

// DirectSlot describes an in-place IAT slot in an original (non-VMP) section
// holding a plaintext resolved API pointer.
type DirectSlot struct {
	SlotRVA uint32          // RVA in original section (.rdata/.idata/.data) holding direct API pointer
	API     x86.ResolvedAPI
}

// TableResult holds the output of ResolveImportTable.
type TableResult struct {
	WinEnv      *x86.WinEnv
	DirectSlots []DirectSlot               // Case A IAT_COPY_INFO slots OR Go/MSVC direct plaintext pointers in original sections
	VMPSlots    map[uint32]x86.ResolvedAPI // populated encrypted/plain slots inside VMP sections (optional diagnostic)
	OEP         uint32
	IsCaseA     bool // Packed without ImportProtection (outer PE Import Dir has all imports)
	IsCaseB     bool // ImportProtection enabled (outer PE Import Dir stripped to decoys)
}

// FixOptions configures iat.Fix.
type FixOptions struct {
	Workers  int
	StripVMP bool // if true and no live .text->VMP refs remain, record VMP sections for stripping
	Verbose  bool
}

// FixResult summarizes the repairs performed by iat.Fix.
type FixResult struct {
	Fixed           bool
	OEP             uint32
	TotalImports    int
	DLLCount        int
	PatchedSites    int
	DirectSlots     int
	UnresolvedSites int
	Imports         []pe.ImportEntry
	AddedRelocs     []pe.RelocFixup
	CanStripVMP     bool // true iff zero non-IAT live references from original code into VMP sections remain
	IATSectionRVA   uint32
	IDTRVA          uint32
}
