package x86

import (
	"fmt"
	"strings"
)

// Canonical 64-bit GPR indices
const (
	RAX = 0
	RCX = 1
	RDX = 2
	RBX = 3
	RSP = 4
	RBP = 5
	RSI = 6
	RDI = 7
	R8  = 8
	R9  = 9
	R10 = 10
	R11 = 11
	R12 = 12
	R13 = 13
	R14 = 14
	R15 = 15

	RegNone = 0xFF
)

// Sub-register encoding: high-byte regs AH=16, CH=17, DH=18, BH=19
const (
	AH = 16
	CH = 17
	DH = 18
	BH = 19
)

// XMM register indices (32..47 when encoded in Operand.Reg)
const (
	XMM0  = 32
	XMM1  = 33
	XMM2  = 34
	XMM3  = 35
	XMM4  = 36
	XMM5  = 37
	XMM6  = 38
	XMM7  = 39
	XMM8  = 40
	XMM9  = 41
	XMM10 = 42
	XMM11 = 43
	XMM12 = 44
	XMM13 = 45
	XMM14 = 46
	XMM15 = 47
)

// Segment overrides
const (
	SegNone = 0
	SegES   = 1
	SegCS   = 2
	SegSS   = 3
	SegDS   = 4
	SegFS   = 5
	SegGS   = 6
)

// Condition codes (x86 standard 0..15)
const (
	CC_O  uint8 = 0  // OF == 1
	CC_NO uint8 = 1  // OF == 0
	CC_B  uint8 = 2  // CF == 1 (C, NAE)
	CC_AE uint8 = 3  // CF == 0 (NC, NB)
	CC_E  uint8 = 4  // ZF == 1 (Z)
	CC_NE uint8 = 5  // ZF == 0 (NZ)
	CC_BE uint8 = 6  // CF == 1 || ZF == 1 (NA)
	CC_A  uint8 = 7  // CF == 0 && ZF == 0 (NBE)
	CC_S  uint8 = 8  // SF == 1
	CC_NS uint8 = 9  // SF == 0
	CC_P  uint8 = 10 // PF == 1 (PE)
	CC_NP uint8 = 11 // PF == 0 (PO)
	CC_L  uint8 = 12 // SF != OF (NGE)
	CC_GE uint8 = 13 // SF == OF (NL)
	CC_LE uint8 = 14 // ZF == 1 || SF != OF (NG)
	CC_G  uint8 = 15 // ZF == 0 && SF == OF (NLE)
)

// RFLAGS bit masks
const (
	FlagCF uint64 = 1 << 0
	FlagPF uint64 = 1 << 2
	FlagAF uint64 = 1 << 4
	FlagZF uint64 = 1 << 6
	FlagSF uint64 = 1 << 7
	FlagTF uint64 = 1 << 8
	FlagIF uint64 = 1 << 9
	FlagDF uint64 = 1 << 10
	FlagOF uint64 = 1 << 11
)

// REP prefix kinds
const (
	RepNone uint8 = 0
	RepE    uint8 = 1 // F3 (REP / REPE / REPZ)
	RepNE   uint8 = 2 // F2 (REPNE / REPNZ)
)

type OpKind uint16

const (
	OpInvalid OpKind = iota
	OpNOP
	OpMOV
	OpMOVZX
	OpMOVSX
	OpMOVSXD
	OpLEA
	OpXCHG
	OpXADD
	OpCMPXCHG
	OpCMPXCHG8B

	// ALU
	OpADD
	OpADC
	OpSUB
	OpSBB
	OpAND
	OpOR
	OpXOR
	OpCMP
	OpTEST
	OpNOT
	OpNEG
	OpINC
	OpDEC

	// Shifts and rotates
	OpSHL
	OpSHR
	OpSAR
	OpROL
	OpROR
	OpRCL
	OpRCR
	OpSHLD
	OpSHRD

	// Multiply / Divide / Sign-extend
	OpMUL
	OpIMUL
	OpDIV
	OpIDIV
	OpCBW
	OpCWDE
	OpCDQE
	OpCWD
	OpCDQ
	OpCQO

	// Bit manipulation
	OpBT
	OpBTS
	OpBTR
	OpBTC
	OpBSF
	OpBSR
	OpBSWAP
	OpPOPCNT
	OpLZCNT
	OpTZCNT

	// Stack
	OpPUSH
	OpPOP
	OpPUSHF
	OpPOPF
	OpPUSHAD
	OpPOPAD
	OpLEAVE
	OpENTER

	// Control flow
	OpJMP
	OpJCC
	OpCALL
	OpRET
	OpRETF
	OpLOOP
	OpLOOPE
	OpLOOPNE
	OpJRCXZ

	// Conditional move / set
	OpCMOVCC
	OpSETCC

	// Flag manipulation
	OpCLC
	OpSTC
	OpCMC
	OpCLD
	OpSTD
	OpLAHF
	OpSAHF

	// String ops
	OpMOVS
	OpSTOS
	OpLODS
	OpSCAS
	OpCMPS

	// System / misc
	OpCPUID
	OpRDTSC
	OpRDTSCP
	OpXGETBV
	OpINT
	OpINT3
	OpINTO
	OpSYSCALL
	OpSYSENTER
	OpUD2
	OpPAUSE
	OpFENCE
	OpPREFETCH
	OpWAIT
	OpXLAT
	OpDAA
	OpDAS
	OpAAA
	OpAAS
	OpAAM
	OpAAD
	OpSALC
	OpBOUND
	OpARPL
	OpMOVSEG
	OpPUSHSEG
	OpPOPSEG

	// Basic SSE / SIMD moves & logicals
	OpMOVDQU
	OpMOVDQA
	OpMOVUPS
	OpMOVAPS
	OpMOVD
	OpMOVQ
	OpMOVSD
	OpMOVSS
	OpPXOR
	OpPOR
	OpPAND
	OpPANDN
	OpPCMPEQB
	OpPCMPEQD
	OpPMOVMSKB
	OpPSHUFD
	OpPUNPCKLBW
	OpPUNPCKLWD
	OpPSLLQ
	OpPSRLQ
	OpPSLLDQ
	OpPSRLDQ
	OpLDMXCSR
	OpSTMXCSR
	OpFXSAVE
	OpFXRSTOR
	OpX87NOP // FPU instructions that can be treated as no-op/stub if encountered
)

type OperKind uint8

const (
	OperNone OperKind = iota
	OperReg           // Reg (0..15, AH..BH, or XMM0..XMM15), Size (1,2,4,8,16)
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
	Size   uint8 // 1, 2, 4, 8, 16
	RIPRel bool
	Disp   int64
	Imm    uint64
}

type Inst struct {
	Op       OpKind
	CC       uint8 // condition code 0..15 for Jcc/CMOVcc/SETcc
	Len      uint8
	OpSize   uint8 // effective operand size (1,2,4,8)
	AddrSize uint8 // 4 or 8
	Rep      uint8 // 0=none, 1=REPE/REP, 2=REPNE
	Lock     bool
	NumOps   uint8
	Ops      [3]Operand
}

var ccNames = [16]string{
	"o", "no", "b", "ae", "e", "ne", "be", "a",
	"s", "ns", "p", "np", "l", "ge", "le", "g",
}

var regNames64 = [16]string{
	"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
	"r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
}

var regNames32 = [16]string{
	"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
	"r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
}

var regNames16 = [16]string{
	"ax", "cx", "dx", "bx", "sp", "bp", "si", "di",
	"r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w",
}

var regNames8 = [16]string{
	"al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil",
	"r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
}

var regNamesHigh8 = [4]string{"ah", "ch", "dh", "bh"}

var segNames = [7]string{"", "es", "cs", "ss", "ds", "fs", "gs"}

func RegName(reg uint8, size uint8) string {
	if reg >= XMM0 && reg <= XMM15 {
		return fmt.Sprintf("xmm%d", reg-XMM0)
	}
	if reg >= AH && reg <= BH {
		return regNamesHigh8[reg-AH]
	}
	if reg >= 16 {
		return fmt.Sprintf("reg%d", reg)
	}
	switch size {
	case 1:
		return regNames8[reg]
	case 2:
		return regNames16[reg]
	case 4:
		return regNames32[reg]
	default:
		return regNames64[reg]
	}
}

var opNames = [...]string{
	OpInvalid:   "invalid",
	OpNOP:       "nop",
	OpMOV:       "mov",
	OpMOVZX:     "movzx",
	OpMOVSX:     "movsx",
	OpMOVSXD:    "movsxd",
	OpLEA:       "lea",
	OpXCHG:      "xchg",
	OpXADD:      "xadd",
	OpCMPXCHG:   "cmpxchg",
	OpCMPXCHG8B: "cmpxchg8b",
	OpADD:       "add",
	OpADC:       "adc",
	OpSUB:       "sub",
	OpSBB:       "sbb",
	OpAND:       "and",
	OpOR:        "or",
	OpXOR:       "xor",
	OpCMP:       "cmp",
	OpTEST:      "test",
	OpNOT:       "not",
	OpNEG:       "neg",
	OpINC:       "inc",
	OpDEC:       "dec",
	OpSHL:       "shl",
	OpSHR:       "shr",
	OpSAR:       "sar",
	OpROL:       "rol",
	OpROR:       "ror",
	OpRCL:       "rcl",
	OpRCR:       "rcr",
	OpSHLD:      "shld",
	OpSHRD:      "shrd",
	OpMUL:       "mul",
	OpIMUL:      "imul",
	OpDIV:       "div",
	OpIDIV:      "idiv",
	OpCBW:       "cbw",
	OpCWDE:      "cwde",
	OpCDQE:      "cdqe",
	OpCWD:       "cwd",
	OpCDQ:       "cdq",
	OpCQO:       "cqo",
	OpBT:        "bt",
	OpBTS:       "bts",
	OpBTR:       "btr",
	OpBTC:       "btc",
	OpBSF:       "bsf",
	OpBSR:       "bsr",
	OpBSWAP:     "bswap",
	OpPOPCNT:    "popcnt",
	OpLZCNT:     "lzcnt",
	OpTZCNT:     "tzcnt",
	OpPUSH:      "push",
	OpPOP:       "pop",
	OpPUSHF:     "pushf",
	OpPOPF:      "popf",
	OpPUSHAD:    "pushad",
	OpPOPAD:     "popad",
	OpLEAVE:     "leave",
	OpENTER:     "enter",
	OpJMP:       "jmp",
	OpJCC:       "j",
	OpCALL:      "call",
	OpRET:       "ret",
	OpRETF:      "retf",
	OpLOOP:      "loop",
	OpLOOPE:     "loope",
	OpLOOPNE:    "loopne",
	OpJRCXZ:     "jrcxz",
	OpCMOVCC:    "cmov",
	OpSETCC:     "set",
	OpCLC:       "clc",
	OpSTC:       "stc",
	OpCMC:       "cmc",
	OpCLD:       "cld",
	OpSTD:       "std",
	OpLAHF:      "lahf",
	OpSAHF:      "sahf",
	OpMOVS:      "movs",
	OpSTOS:      "stos",
	OpLODS:      "lods",
	OpSCAS:      "scas",
	OpCMPS:      "cmps",
	OpCPUID:     "cpuid",
	OpRDTSC:     "rdtsc",
	OpRDTSCP:    "rdtscp",
	OpXGETBV:    "xgetbv",
	OpINT:       "int",
	OpINT3:      "int3",
	OpINTO:      "into",
	OpSYSCALL:   "syscall",
	OpSYSENTER:  "sysenter",
	OpUD2:       "ud2",
	OpPAUSE:     "pause",
	OpFENCE:     "mfence",
	OpPREFETCH:  "prefetch",
	OpWAIT:      "wait",
	OpXLAT:      "xlat",
	OpDAA:       "daa",
	OpDAS:       "das",
	OpAAA:       "aaa",
	OpAAS:       "aas",
	OpAAM:       "aam",
	OpAAD:       "aad",
	OpSALC:      "salc",
	OpBOUND:     "bound",
	OpARPL:      "arpl",
	OpMOVSEG:    "mov",
	OpPUSHSEG:   "push",
	OpPOPSEG:    "pop",
	OpMOVDQU:    "movdqu",
	OpMOVDQA:    "movdqa",
	OpMOVUPS:    "movups",
	OpMOVAPS:    "movaps",
	OpMOVD:      "movd",
	OpMOVQ:      "movq",
	OpMOVSD:     "movsd",
	OpMOVSS:     "movss",
	OpPXOR:      "pxor",
	OpPOR:       "por",
	OpPAND:      "pand",
	OpPANDN:     "pandn",
	OpPCMPEQB:   "pcmpeqb",
	OpPCMPEQD:   "pcmpeqd",
	OpPMOVMSKB:  "pmovmskb",
	OpPSHUFD:    "pshufd",
	OpPUNPCKLBW: "punpcklbw",
	OpPUNPCKLWD: "punpcklwd",
	OpPSLLQ:     "psllq",
	OpPSRLQ:     "psrlq",
	OpPSLLDQ:    "pslldq",
	OpPSRLDQ:    "psrldq",
	OpLDMXCSR:   "ldmxcsr",
	OpSTMXCSR:   "stmxcsr",
	OpFXSAVE:    "fxsave",
	OpFXRSTOR:   "fxrstor",
	OpX87NOP:    "fnop",
}

func (op OpKind) String() string {
	if int(op) < len(opNames) && opNames[op] != "" {
		return opNames[op]
	}
	return fmt.Sprintf("op_%d", op)
}

func sizePtrName(sz uint8) string {
	switch sz {
	case 1:
		return "byte ptr "
	case 2:
		return "word ptr "
	case 4:
		return "dword ptr "
	case 8:
		return "qword ptr "
	case 16:
		return "xmmword ptr "
	default:
		return ""
	}
}

func (ins Inst) formatOp(op Operand, pc uint64) string {
	switch op.Kind {
	case OperReg:
		return RegName(op.Reg, op.Size)
	case OperImm:
		return fmt.Sprintf("0x%x", op.Imm)
	case OperRel:
		target := uint64(int64(pc+uint64(ins.Len)) + op.Disp)
		return fmt.Sprintf("0x%x", target)
	case OperMem:
		var sb strings.Builder
		sb.WriteString(sizePtrName(op.Size))
		if op.Seg != SegNone && int(op.Seg) < len(segNames) {
			sb.WriteString(segNames[op.Seg])
			sb.WriteByte(':')
		}
		sb.WriteByte('[')
		addrSz := ins.AddrSize
		if addrSz == 0 {
			addrSz = 8
		}
		first := true
		if op.RIPRel {
			sb.WriteString("rip")
			first = false
		} else if op.Base != RegNone {
			sb.WriteString(RegName(op.Base, addrSz))
			first = false
		}
		if op.Index != RegNone {
			if !first {
				sb.WriteByte('+')
			}
			sb.WriteString(RegName(op.Index, addrSz))
			if op.Scale > 1 {
				fmt.Fprintf(&sb, "*%d", op.Scale)
			}
			first = false
		}
		if op.Disp != 0 || first {
			if first {
				fmt.Fprintf(&sb, "0x%x", uint64(op.Disp))
			} else if op.Disp > 0 {
				fmt.Fprintf(&sb, "+0x%x", op.Disp)
			} else {
				fmt.Fprintf(&sb, "-0x%x", -op.Disp)
			}
		}
		sb.WriteByte(']')
		return sb.String()
	default:
		return ""
	}
}

func (ins Inst) String(pc uint64) string {
	if ins.Op == OpInvalid {
		return "invalid"
	}
	var sb strings.Builder
	if ins.Lock {
		sb.WriteString("lock ")
	}
	if ins.Rep == RepE {
		if ins.Op == OpCMPS || ins.Op == OpSCAS {
			sb.WriteString("repe ")
		} else {
			sb.WriteString("rep ")
		}
	} else if ins.Rep == RepNE {
		sb.WriteString("repne ")
	}

	switch ins.Op {
	case OpJCC:
		sb.WriteByte('j')
		sb.WriteString(ccNames[ins.CC&15])
	case OpCMOVCC:
		sb.WriteString("cmov")
		sb.WriteString(ccNames[ins.CC&15])
	case OpSETCC:
		sb.WriteString("set")
		sb.WriteString(ccNames[ins.CC&15])
	case OpMOVS, OpSTOS, OpLODS, OpSCAS, OpCMPS:
		sb.WriteString(ins.Op.String())
		switch ins.OpSize {
		case 1:
			sb.WriteByte('b')
		case 2:
			sb.WriteByte('w')
		case 4:
			sb.WriteByte('d')
		case 8:
			sb.WriteByte('q')
		}
	case OpPUSHF:
		if ins.OpSize == 8 {
			sb.WriteString("pushfq")
		} else if ins.OpSize == 2 {
			sb.WriteString("pushfw")
		} else {
			sb.WriteString("pushfd")
		}
	case OpPOPF:
		if ins.OpSize == 8 {
			sb.WriteString("popfq")
		} else if ins.OpSize == 2 {
			sb.WriteString("popfw")
		} else {
			sb.WriteString("popfd")
		}
	case OpJRCXZ:
		if ins.AddrSize == 8 {
			sb.WriteString("jrcxz")
		} else if ins.AddrSize == 2 {
			sb.WriteString("jcxz")
		} else {
			sb.WriteString("jecxz")
		}
	default:
		sb.WriteString(ins.Op.String())
	}

	for i := uint8(0); i < ins.NumOps; i++ {
		if i == 0 {
			sb.WriteByte(' ')
		} else {
			sb.WriteString(", ")
		}
		sb.WriteString(ins.formatOp(ins.Ops[i], pc))
	}
	return sb.String()
}
