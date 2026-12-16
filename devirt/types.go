package devirt

// FuncKind classifies how VMProtect protected a function.
type FuncKind uint8

const (
	KindUnknown FuncKind = iota
	KindVirt             // Virtualization [V]
	KindMut              // Mutation [M]
	KindUltra            // Ultra [U]
)

// String returns the canonical short label for FuncKind.
func (k FuncKind) String() string {
	switch k {
	case KindVirt:
		return "VIRT"
	case KindMut:
		return "MUT"
	case KindUltra:
		return "ULTRA"
	default:
		return "UNKNOWN"
	}
}

// CandidateFunc describes a discovered protected function entry in the PE image.
type CandidateFunc struct {
	EntryRVA     uint32
	VMPTargetRVA uint32
	Kind         FuncKind
	Name         string // optional symbol/auto name like "sub_140001000"
}

// ExprID is an arena index identifying a hash-consed symbolic expression node.
type ExprID uint32

// ExprInvalid represents an unset / unchanged expression reference.
const ExprInvalid ExprID = 0

// ExprOp identifies the operation performed by an Expr node.
type ExprOp uint8

const (
	EInvalid ExprOp = iota
	EConst
	ERegIn
	EStackIn
	EAdd
	ESub
	EMul
	EIMul
	EUDiv
	ESDiv
	EAnd
	EOr
	EXor
	ENot
	ENeg
	EShl
	EShr
	ESar
	ERol
	ERor
	EZExt
	ESExt
	ETrunc
	ECmp
	ESelect
	ELoad
	ECallRet
)

// String returns a human-readable mnemonic for ExprOp.
func (op ExprOp) String() string {
	switch op {
	case EConst:
		return "const"
	case ERegIn:
		return "reg_in"
	case EStackIn:
		return "stack_in"
	case EAdd:
		return "+"
	case ESub:
		return "-"
	case EMul:
		return "*"
	case EIMul:
		return "s*"
	case EUDiv:
		return "u/"
	case ESDiv:
		return "s/"
	case EAnd:
		return "&"
	case EOr:
		return "|"
	case EXor:
		return "^"
	case ENot:
		return "~"
	case ENeg:
		return "-"
	case EShl:
		return "<<"
	case EShr:
		return ">>"
	case ESar:
		return "s>>"
	case ERol:
		return "rol"
	case ERor:
		return "ror"
	case EZExt:
		return "zext"
	case ESExt:
		return "sext"
	case ETrunc:
		return "trunc"
	case ECmp:
		return "cmp"
	case ESelect:
		return "select"
	case ELoad:
		return "load"
	case ECallRet:
		return "call_ret"
	default:
		return "invalid"
	}
}

// Expr is a compact value node stored inside an ExprArena.
type Expr struct {
	Op      ExprOp
	Width   uint8 // 8, 16, 32, 64
	Aux     uint8 // Reg index for ERegIn/ECallRet, CC (0..15) for ECmp, Seg (x86.Seg*) for ELoad
	A, B, C ExprID
	Imm     uint64 // constant, stack offset (int64 bitcast), or 0-based StmtCall index for ECallRet
}

