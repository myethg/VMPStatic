package devirt

import (
	"fmt"

	"github.com/notsnakesilent/VMPStatic/x86"
)

// IRFunc represents a lifted SSA VMIL control-flow graph for a single
// virtualized, mutated, or ultra-protected function.
type IRFunc struct {
	EntryRVA      uint32
	Kind          FuncKind
	Is64          bool
	Arena         *ExprArena
	Blocks        []*IRBlock
	Complete      bool   // true iff 100% of reachable blocks lifted with 0 unknown/unsafe ops
	Diag          string // diagnostic reason if Complete == false
	HandlerCount  int
	LUTSynthCount int
}

// IRStmtKind identifies the kind of side-effecting statement inside an IRBlock.
type IRStmtKind uint8

const (
	StmtAssign IRStmtKind = iota // Dst = Val
	StmtStore                    // [Addr] = Val (size Width, seg Seg)
	StmtCall                     // Call TargetVA (or Indirect ExprID), side effects on caller-saved regs
)

func (k IRStmtKind) String() string {
	switch k {
	case StmtAssign:
		return "ASSIGN"
	case StmtStore:
		return "STORE"
	case StmtCall:
		return "CALL"
	default:
		return fmt.Sprintf("STMT(%d)", uint8(k))
	}
}

// IRStmt represents an ordered side effect within a basic block:
//   - StmtAssign: assigns Val to either native register DstReg (DstSlot < 0)
//     or virtual temporary slot DstSlot (>= 0).
//   - StmtStore: writes Val of width Width bits to memory [Seg:Addr].
//   - StmtCall: calls static TargetVA (if TargetVA != 0) or indirect target Addr
//     (if TargetVA == 0 && Addr != ExprInvalid), updating caller-saved regs.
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

// TermKind identifies how control exits an IRBlock.
type TermKind uint8

const (
	TermJmp      TermKind = iota // unconditional jump to TrueBB
	TermBr                       // if Cond then TrueBB else FalseBB
	TermRet                      // return RetVal (RAX/EAX) + modified regs + StackPop
	TermIndirect                 // unresolved indirect jump (marks Complete=false)
)

func (k TermKind) String() string {
	switch k {
	case TermJmp:
		return "JMP"
	case TermBr:
		return "BR"
	case TermRet:
		return "RET"
	case TermIndirect:
		return "INDIRECT"
	default:
		return fmt.Sprintf("TERM(%d)", uint8(k))
	}
}

// IRBlock is a basic block in the lifted function CFG.
//
// Block-boundary register transfer convention:
//   - Expressions inside a block reference architectural registers at the start
//     of that block via ERegIn(width, reg).
//   - OutRegs[r] gives the live register expression leaving the block for
//     register r; ExprInvalid means register r is unchanged relative to block
//     entry (or dead/untouched).
//   - Explicit StmtAssign statements (DstSlot == -1, DstReg == r) may also
//     appear in Stmts (e.g. for loop-carried / block-edge updates) and are kept
//     consistent with OutRegs.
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

// NewIRFunc allocates a new IRFunc with an initialized ExprArena.
func NewIRFunc(entryRVA uint32, kind FuncKind, is64 bool, arena *ExprArena) *IRFunc {
	if arena == nil {
		arena = NewExprArena()
	}
	return &IRFunc{
		EntryRVA: entryRVA,
		Kind:     kind,
		Is64:     is64,
		Arena:    arena,
	}
}

// NewBlock allocates and appends a new IRBlock with default invalid branch targets.
func (fn *IRFunc) NewBlock(keyVIP uint64) *IRBlock {
	bb := &IRBlock{
		ID:      len(fn.Blocks),
		KeyVIP:  keyVIP,
		TrueBB:  -1,
		FalseBB: -1,
	}
	fn.Blocks = append(fn.Blocks, bb)
	return bb
}

// WordBits returns 64 for x64 functions and 32 for x86 functions.
func (fn *IRFunc) WordBits() uint8 {
	if fn.Is64 {
		return 64
	}
	return 32
}

// NumRegs returns 16 for x64 functions and 8 for x86 functions.
func (fn *IRFunc) NumRegs() int {
	if fn.Is64 {
		return 16
	}
	return 8
}

// MarkIncomplete marks the function incomplete and records the first diagnostic reason.
func (fn *IRFunc) MarkIncomplete(diag string) {
	fn.Complete = false
	if fn.Diag == "" && diag != "" {
		fn.Diag = diag
	}
}

// Successors returns the valid outgoing basic block indices of b.
func (b *IRBlock) Successors() []int {
	switch b.Term {
	case TermJmp:
		if b.TrueBB >= 0 {
			return []int{b.TrueBB}
		}
	case TermBr:
		var out []int
		if b.TrueBB >= 0 {
			out = append(out, b.TrueBB)
		}
		if b.FalseBB >= 0 && b.FalseBB != b.TrueBB {
			out = append(out, b.FalseBB)
		}
		return out
	}
	return nil
}

// RegName returns the canonical architectural register name for reg at the given bit width.
func RegName(reg uint8, bits uint8) string {
	switch bits {
	case 8:
		switch reg {
		case x86.RAX:
			return "al"
		case x86.RCX:
			return "cl"
		case x86.RDX:
			return "dl"
		case x86.RBX:
			return "bl"
		case x86.RSP:
			return "spl"
		case x86.RBP:
			return "bpl"
		case x86.RSI:
			return "sil"
		case x86.RDI:
			return "dil"
		case x86.R8:
			return "r8b"
		case x86.R9:
			return "r9b"
		case x86.R10:
			return "r10b"
		case x86.R11:
			return "r11b"
		case x86.R12:
			return "r12b"
		case x86.R13:
			return "r13b"
		case x86.R14:
			return "r14b"
		case x86.R15:
			return "r15b"
		case x86.AH:
			return "ah"
		case x86.CH:
			return "ch"
		case x86.DH:
			return "dh"
		case x86.BH:
			return "bh"
		}
	case 16:
		names16 := [16]string{
			"ax", "cx", "dx", "bx", "sp", "bp", "si", "di",
			"r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w",
		}
		if int(reg) < len(names16) {
			return names16[reg]
		}
	case 32:
		names32 := [16]string{
			"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
			"r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
		}
		if int(reg) < len(names32) {
			return names32[reg]
		}
	default:
		names64 := [16]string{
			"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
			"r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
		}
		if int(reg) < len(names64) {
			return names64[reg]
		}
	}
	return fmt.Sprintf("r%d", reg)
}

// SegName returns the segment prefix name ("fs", "gs", etc.), or "" for default segments.
func SegName(seg uint8) string {
	switch seg {
	case x86.SegES:
		return "es"
	case x86.SegCS:
		return "cs"
	case x86.SegSS:
		return "ss"
	case x86.SegDS:
		return "ds"
	case x86.SegFS:
		return "fs"
	case x86.SegGS:
		return "gs"
	default:
		return ""
	}
}

// CCName returns the mnemonic suffix for an x86 condition code (0..15).
func CCName(cc uint8) string {
	names := [16]string{
		"o", "no", "b", "ae", "e", "ne", "be", "a",
		"s", "ns", "p", "np", "l", "ge", "le", "g",
	}
	if int(cc) < len(names) {
		return names[cc]
	}
	return fmt.Sprintf("cc%d", cc)
}

// InvertCC returns the logical negation of an x86 condition code (cc ^ 1).
func InvertCC(cc uint8) uint8 {
	return cc ^ 1
}

// IsCalleeSaved returns true if architectural register reg is callee-saved under
// standard Win64 / Win32 calling conventions (or RSP/ESP).
func IsCalleeSaved(reg uint8, is64 bool) bool {
	if is64 {
		switch reg {
		case x86.RBX, x86.RSP, x86.RBP, x86.RSI, x86.RDI, x86.R12, x86.R13, x86.R14, x86.R15:
			return true
		}
		return false
	}
	switch reg {
	case x86.RBX, x86.RSP, x86.RBP, x86.RSI, x86.RDI:
		return true
	}
	return false
}
