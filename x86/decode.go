package x86

import (
	"encoding/binary"
	"sync/atomic"

	"github.com/notsnakesilent/VMPStatic/pe"
)

// decodeReg8 maps a 3-bit/4-bit register index to canonical 8-bit register id.
// Without REX, indices 4..7 are AH/CH/DH/BH (16..19).
// With REX, indices 4..7 are SPL/BPL/SIL/DIL (4..7) and 8..15 are R8B..R15B.
func decodeReg8(r uint8, hasRex bool) uint8 {
	if !hasRex && r >= 4 && r <= 7 {
		return AH + (r - 4)
	}
	return r
}

func decodeReg(r uint8, size uint8, hasRex bool) uint8 {
	if size == 1 {
		return decodeReg8(r, hasRex)
	}
	return r
}

func makeRegOp(r uint8, size uint8, hasRex bool) Operand {
	return Operand{Kind: OperReg, Reg: decodeReg(r, size, hasRex), Size: size}
}

func makeXMMOp(r uint8, size uint8) Operand {
	return Operand{Kind: OperReg, Reg: XMM0 + (r & 15), Size: size}
}

func makeImmOp(v uint64, size uint8) Operand {
	return Operand{Kind: OperImm, Imm: v, Size: size}
}

func makeRelOp(disp int64, size uint8) Operand {
	return Operand{Kind: OperRel, Disp: disp, Size: size}
}

var aluOps = [8]OpKind{
	OpADD, OpOR, OpADC, OpSBB, OpAND, OpSUB, OpXOR, OpCMP,
}

// shiftOps covers C0/C1/D0/D1/D2/D3 /0../7 including undocumented SAL /6!
var shiftOps = [8]OpKind{
	OpROL, OpROR, OpRCL, OpRCR, OpSHL, OpSHR, OpSHL, OpSAR,
}

func readU16LE(b []byte, pos int) (uint16, bool) {
	if pos+2 > len(b) {
		return 0, false
	}
	return binary.LittleEndian.Uint16(b[pos:]), true
}

func readU32LE(b []byte, pos int) (uint32, bool) {
	if pos+4 > len(b) {
		return 0, false
	}
	return binary.LittleEndian.Uint32(b[pos:]), true
}

func readU64LE(b []byte, pos int) (uint64, bool) {
	if pos+8 > len(b) {
		return 0, false
	}
	return binary.LittleEndian.Uint64(b[pos:]), true
}

func readImmSext(code []byte, pos int, immSize uint8, targetSize uint8) (uint64, int, bool) {
	switch immSize {
	case 1:
		if pos >= len(code) {
			return 0, pos, false
		}
		v := uint64(int64(int8(code[pos])))
		return maskSize(v, targetSize), pos + 1, true
	case 2:
		d, ok := readU16LE(code, pos)
		if !ok {
			return 0, pos, false
		}
		v := uint64(int64(int16(d)))
		return maskSize(v, targetSize), pos + 2, true
	case 4:
		d, ok := readU32LE(code, pos)
		if !ok {
			return 0, pos, false
		}
		v := uint64(int64(int32(d)))
		return maskSize(v, targetSize), pos + 4, true
	case 8:
		d, ok := readU64LE(code, pos)
		if !ok {
			return 0, pos, false
		}
		return d, pos + 8, true
	}
	return 0, pos, false
}

func maskSize(v uint64, sz uint8) uint64 {
	switch sz {
	case 1:
		return v & 0xFF
	case 2:
		return v & 0xFFFF
	case 4:
		return v & 0xFFFFFFFF
	default:
		return v
	}
}

// parseModRM decodes ModRM + optional SIB + displacement into (regField, rmOperand, newPos, ok).
// Properly sign-extends disp8/disp32 in 64-bit mode and distinguishes SIB index=4 (RIZ, REX.X=0) vs R12 (REX.X=1).
func parseModRM(code []byte, pos int, is64 bool, addrSize uint8, seg uint8,
	hasRex bool, rexR, rexX, rexB uint8, rmSize uint8, rmIsXMM bool) (uint8, Operand, int, bool) {
	if pos >= len(code) {
		return 0, Operand{}, pos, false
	}
	modrm := code[pos]
	pos++
	mod := modrm >> 6
	reg := ((modrm >> 3) & 7) | (rexR << 3)
	rm3 := modrm & 7

	if mod == 3 {
		rm := rm3 | (rexB << 3)
		if rmIsXMM {
			return reg, makeXMMOp(rm, rmSize), pos, true
		}
		return reg, makeRegOp(rm, rmSize, hasRex), pos, true
	}

	op := Operand{
		Kind:  OperMem,
		Base:  RegNone,
		Index: RegNone,
		Scale: 1,
		Seg:   seg,
		Size:  rmSize,
	}

	// 16-bit addressing mode (0x67 prefix in 32-bit mode)
	if addrSize == 2 {
		switch rm3 {
		case 0:
			op.Base, op.Index = RBX, RSI
		case 1:
			op.Base, op.Index = RBX, RDI
		case 2:
			op.Base, op.Index = RBP, RSI
		case 3:
			op.Base, op.Index = RBP, RDI
		case 4:
			op.Base = RSI
		case 5:
			op.Base = RDI
		case 6:
			if mod == 0 {
				d, ok := readU16LE(code, pos)
				if !ok {
					return 0, Operand{}, pos, false
				}
				op.Disp = int64(d)
				return reg, op, pos + 2, true
			}
			op.Base = RBP
		case 7:
			op.Base = RBX
		}
		if mod == 1 {
			if pos >= len(code) {
				return 0, Operand{}, pos, false
			}
			op.Disp = int64(int8(code[pos]))
			pos++
		} else if mod == 2 {
			d, ok := readU16LE(code, pos)
			if !ok {
				return 0, Operand{}, pos, false
			}
			op.Disp = int64(int16(d))
			pos += 2
		}
		return reg, op, pos, true
	}

	// 32-bit or 64-bit addressing mode
	if rm3 == 4 {
		// SIB byte follows
		if pos >= len(code) {
			return 0, Operand{}, pos, false
		}
		sib := code[pos]
		pos++
		scale := uint8(1) << (sib >> 6)
		idx3 := (sib >> 3) & 7
		base3 := sib & 7
		idx := idx3 | (rexX << 3)
		base := base3 | (rexB << 3)

		// idx == 4 (REX.X=0, idx3=4) is RIZ/EIZ (no index); idx == 12 (REX.X=1, idx3=4) is R12.
		if idx != 4 {
			op.Index = idx
			op.Scale = scale
		}

		if mod == 0 && base3 == 5 {
			d, ok := readU32LE(code, pos)
			if !ok {
				return 0, Operand{}, pos, false
			}
			pos += 4
			if is64 {
				op.Disp = int64(int32(d))
			} else {
				op.Disp = int64(uint64(d))
			}
			return reg, op, pos, true
		}
		op.Base = base
	} else if mod == 0 && rm3 == 5 {
		d, ok := readU32LE(code, pos)
		if !ok {
			return 0, Operand{}, pos, false
		}
		pos += 4
		if is64 {
			op.RIPRel = true
			op.Disp = int64(int32(d))
		} else {
			op.Disp = int64(uint64(d))
		}
		return reg, op, pos, true
	} else {
		op.Base = rm3 | (rexB << 3)
	}

	if mod == 1 {
		if pos >= len(code) {
			return 0, Operand{}, pos, false
		}
		op.Disp = int64(int8(code[pos]))
		pos++
	} else if mod == 2 {
		d, ok := readU32LE(code, pos)
		if !ok {
			return 0, Operand{}, pos, false
		}
		pos += 4
		op.Disp = int64(int32(d))
	}
	return reg, op, pos, true
}

// Decode decodes a single x86 or x86-64 instruction from code with zero heap allocations.
// Returns Inst{Op: OpInvalid} if decoding fails or bytes are truncated.
func Decode(code []byte, is64 bool) Inst {
	n := len(code)
	if n == 0 {
		return Inst{}
	}
	maxLen := n
	if maxLen > 15 {
		maxLen = 15
	}

	pos := 0
	var (
		has66   bool
		has67   bool
		hasLock bool
		rep     uint8 // 0=none, 1=F3, 2=F2
		seg     uint8
		hasRex  bool
		rex     uint8
	)

	// 1. Parse legacy prefixes
	for pos < maxLen {
		b := code[pos]
		switch b {
		case 0x66:
			has66 = true
		case 0x67:
			has67 = true
		case 0xF0:
			hasLock = true
		case 0xF3:
			rep = RepE
		case 0xF2:
			rep = RepNE
		case 0x26:
			seg = SegES
		case 0x2E:
			seg = SegCS
		case 0x36:
			seg = SegSS
		case 0x3E:
			seg = SegDS
		case 0x64:
			seg = SegFS
		case 0x65:
			seg = SegGS
		default:
			goto doneLegacy
		}
		pos++
	}
doneLegacy:

	// 2. Parse REX prefix (in 64-bit mode only; multiple REX bytes keep the last one)
	if is64 {
		for pos < maxLen && (code[pos]&0xF0) == 0x40 {
			hasRex = true
			rex = code[pos]
			pos++
		}
	}

	if pos >= n {
		return Inst{}
	}

	rexW := (rex >> 3) & 1
	rexR := (rex >> 2) & 1
	rexX := (rex >> 1) & 1
	rexB := rex & 1

	// Effective operand & address sizes
	opSize := uint8(4)
	if rexW != 0 {
		opSize = 8
	} else if has66 {
		opSize = 2
	}

	addrSize := uint8(4)
	if is64 {
		if has67 {
			addrSize = 4
		} else {
			addrSize = 8
		}
	} else {
		if has67 {
			addrSize = 2
		} else {
			addrSize = 4
		}
	}

	// Default stack/branch operand size in 64-bit mode (defaults to 64-bit; 66 shrinks to 16-bit)
	def64Size := uint8(4)
	if is64 {
		if has66 && rexW == 0 {
			def64Size = 2
		} else {
			def64Size = 8
		}
	} else if has66 {
		def64Size = 2
	}

	// Immediate size for 32/64-bit operand ops (64-bit ops still use sign-extended imm32!)
	immSize := opSize
	if immSize == 8 {
		immSize = 4
	}

	ins := Inst{
		OpSize:   opSize,
		AddrSize: addrSize,
		Rep:      rep,
		Lock:     hasLock,
	}

	op1 := code[pos]
	pos++

	// 3. Dispatch 2-byte / 3-byte 0F escape
	if op1 == 0x0F {
		return decode0F(code, pos, is64, has66, rep, seg, hasRex, rexW, rexR, rexX, rexB, opSize, addrSize, def64Size, ins)
	}

	// 4. Primary 1-byte opcodes
	switch op1 {
	// Standard ALU r/m, r / r, r/m / AL/rAX, imm (0x00..0x3F)
	case 0x00, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38: // ALU r/m8, r8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = aluOps[(op1>>3)&7]
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, 1, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39: // ALU r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = aluOps[(op1>>3)&7]
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x02, 0x0A, 0x12, 0x1A, 0x22, 0x2A, 0x32, 0x3A: // ALU r8, r/m8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = aluOps[(op1>>3)&7]
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, 1, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x03, 0x0B, 0x13, 0x1B, 0x23, 0x2B, 0x33, 0x3B: // ALU r, r/m
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = aluOps[(op1>>3)&7]
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x04, 0x0C, 0x14, 0x1C, 0x24, 0x2C, 0x34, 0x3C: // ALU AL, imm8
		if pos >= n {
			return Inst{}
		}
		ins.Op = aluOps[(op1>>3)&7]
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = Operand{Kind: OperReg, Reg: RAX, Size: 1}
		ins.Ops[1] = makeImmOp(uint64(code[pos]), 1)
		ins.Len = uint8(pos + 1)
		return ins

	case 0x05, 0x0D, 0x15, 0x1D, 0x25, 0x2D, 0x35, 0x3D: // ALU rAX, imm16/32
		imm, np, ok := readImmSext(code, pos, immSize, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = aluOps[(op1>>3)&7]
		ins.NumOps = 2
		ins.Ops[0] = Operand{Kind: OperReg, Reg: RAX, Size: opSize}
		ins.Ops[1] = makeImmOp(imm, opSize)
		ins.Len = uint8(np)
		return ins

	// Legacy 32-bit segment PUSH/POP and BCD ops
	case 0x06, 0x0E, 0x16, 0x1E: // PUSH ES/CS/SS/DS (32-bit only)
		if is64 {
			return Inst{}
		}
		var s uint8
		switch op1 {
		case 0x06:
			s = SegES
		case 0x0E:
			s = SegCS
		case 0x16:
			s = SegSS
		case 0x1E:
			s = SegDS
		}
		ins.Op = OpPUSHSEG
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = Operand{Kind: OperImm, Imm: uint64(s), Size: def64Size}
		ins.Len = uint8(pos)
		return ins

	case 0x07, 0x17, 0x1F: // POP ES/SS/DS (32-bit only)
		if is64 {
			return Inst{}
		}
		var s uint8
		switch op1 {
		case 0x07:
			s = SegES
		case 0x17:
			s = SegSS
		case 0x1F:
			s = SegDS
		}
		ins.Op = OpPOPSEG
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = Operand{Kind: OperImm, Imm: uint64(s), Size: def64Size}
		ins.Len = uint8(pos)
		return ins

	case 0x27:
		if is64 {
			return Inst{}
		}
		ins.Op = OpDAA
		ins.Len = uint8(pos)
		return ins
	case 0x2F:
		if is64 {
			return Inst{}
		}
		ins.Op = OpDAS
		ins.Len = uint8(pos)
		return ins
	case 0x37:
		if is64 {
			return Inst{}
		}
		ins.Op = OpAAA
		ins.Len = uint8(pos)
		return ins
	case 0x3F:
		if is64 {
			return Inst{}
		}
		ins.Op = OpAAS
		ins.Len = uint8(pos)
		return ins

	// 0x40..0x4F: INC/DEC r32/r16 in 32-bit mode (REX already consumed in 64-bit mode)
	case 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47:
		ins.Op = OpINC
		ins.NumOps = 1
		ins.Ops[0] = Operand{Kind: OperReg, Reg: op1 & 7, Size: opSize}
		ins.Len = uint8(pos)
		return ins

	case 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F:
		ins.Op = OpDEC
		ins.NumOps = 1
		ins.Ops[0] = Operand{Kind: OperReg, Reg: op1 & 7, Size: opSize}
		ins.Len = uint8(pos)
		return ins

	// 0x50..0x5F: PUSH/POP r
	case 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57:
		ins.Op = OpPUSH
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = Operand{Kind: OperReg, Reg: (op1 & 7) | (rexB << 3), Size: def64Size}
		ins.Len = uint8(pos)
		return ins

	case 0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F:
		ins.Op = OpPOP
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = Operand{Kind: OperReg, Reg: (op1 & 7) | (rexB << 3), Size: def64Size}
		ins.Len = uint8(pos)
		return ins

	case 0x60: // PUSHAD (32-bit only)
		if is64 {
			return Inst{}
		}
		ins.Op = OpPUSHAD
		ins.Len = uint8(pos)
		return ins

	case 0x61: // POPAD (32-bit only)
		if is64 {
			return Inst{}
		}
		ins.Op = OpPOPAD
		ins.Len = uint8(pos)
		return ins

	case 0x62: // BOUND (32-bit only)
		if is64 {
			return Inst{}
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpBOUND
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x63: // MOVSXD (64-bit) or ARPL (32-bit)
		if is64 {
			reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 4, false)
			if !ok {
				return Inst{}
			}
			ins.Op = OpMOVSXD
			ins.NumOps = 2
			ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
			ins.Ops[1] = rm
			ins.Len = uint8(np)
			return ins
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 2, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpARPL
		ins.OpSize = 2
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, 2, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x68: // PUSH imm16/32 (sign-extended to def64Size)
		isz := uint8(4)
		if def64Size == 2 {
			isz = 2
		}
		imm, np, ok := readImmSext(code, pos, isz, def64Size)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPUSH
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(imm, def64Size)
		ins.Len = uint8(np)
		return ins

	case 0x6A: // PUSH imm8 (sign-extended to def64Size)
		imm, np, ok := readImmSext(code, pos, 1, def64Size)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPUSH
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(imm, def64Size)
		ins.Len = uint8(np)
		return ins

	case 0x69: // IMUL r, r/m, imm16/32
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		imm, np2, ok := readImmSext(code, np, immSize, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = OpIMUL
		ins.NumOps = 3
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Ops[2] = makeImmOp(imm, opSize)
		ins.Len = uint8(np2)
		return ins

	case 0x6B: // IMUL r, r/m, imm8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		imm, np2, ok := readImmSext(code, np, 1, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = OpIMUL
		ins.NumOps = 3
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Ops[2] = makeImmOp(imm, opSize)
		ins.Len = uint8(np2)
		return ins

	// 0x70..0x7F: Jcc rel8
	case 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77,
		0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E, 0x7F:
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpJCC
		ins.CC = op1 & 0xF
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int8(code[pos])), def64Size)
		ins.Len = uint8(pos + 1)
		return ins

	// Group 1 ALU r/m, imm
	case 0x80, 0x82: // r/m8, imm8 (0x82 is 32-bit alias of 0x80)
		if op1 == 0x82 && is64 {
			return Inst{}
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok || np >= n {
			return Inst{}
		}
		ins.Op = aluOps[reg&7]
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0x81: // r/m, imm16/32
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		imm, np2, ok := readImmSext(code, np, immSize, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = aluOps[reg&7]
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(imm, opSize)
		ins.Len = uint8(np2)
		return ins

	case 0x83: // r/m, sign-extended imm8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		imm, np2, ok := readImmSext(code, np, 1, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = aluOps[reg&7]
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(imm, opSize)
		ins.Len = uint8(np2)
		return ins

	case 0x84: // TEST r/m8, r8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpTEST
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, 1, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x85: // TEST r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpTEST
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x86: // XCHG r/m8, r8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpXCHG
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, 1, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x87: // XCHG r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpXCHG
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x88: // MOV r/m8, r8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, 1, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x89: // MOV r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0x8A: // MOV r8, r/m8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, 1, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x8B: // MOV r, r/m
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x8C: // MOV r/m16, Sreg
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 2, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVSEG
		ins.OpSize = 2
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(uint64((reg&7)+1), 2)
		ins.Len = uint8(np)
		return ins

	case 0x8D: // LEA r, m
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok || rm.Kind != OperMem {
			return Inst{}
		}
		ins.Op = OpLEA
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x8E: // MOV Sreg, r/m16
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 2, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVSEG
		ins.OpSize = 2
		ins.NumOps = 2
		ins.Ops[0] = makeImmOp(uint64((reg&7)+1), 2)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x8F: // POP r/m (reg==0)
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, def64Size, false)
		if !ok || (reg&7) != 0 {
			return Inst{}
		}
		ins.Op = OpPOP
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	// 0x90..0x97: NOP / PAUSE / XCHG rAX, r
	case 0x90:
		if rep == RepE && rexB == 0 {
			ins.Op = OpPAUSE
			ins.Rep = RepNone
			ins.Len = uint8(pos)
			return ins
		}
		if rexB == 0 {
			ins.Op = OpNOP
			ins.Len = uint8(pos)
			return ins
		}
		ins.Op = OpXCHG
		ins.NumOps = 2
		ins.Ops[0] = Operand{Kind: OperReg, Reg: RAX, Size: opSize}
		ins.Ops[1] = Operand{Kind: OperReg, Reg: rexB << 3, Size: opSize}
		ins.Len = uint8(pos)
		return ins

	case 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97:
		ins.Op = OpXCHG
		ins.NumOps = 2
		ins.Ops[0] = Operand{Kind: OperReg, Reg: RAX, Size: opSize}
		ins.Ops[1] = Operand{Kind: OperReg, Reg: (op1 & 7) | (rexB << 3), Size: opSize}
		ins.Len = uint8(pos)
		return ins

	case 0x98: // CBW / CWDE / CDQE
		switch opSize {
		case 2:
			ins.Op = OpCBW
		case 8:
			ins.Op = OpCDQE
		default:
			ins.Op = OpCWDE
		}
		ins.Len = uint8(pos)
		return ins

	case 0x99: // CWD / CDQ / CQO
		switch opSize {
		case 2:
			ins.Op = OpCWD
		case 8:
			ins.Op = OpCQO
		default:
			ins.Op = OpCDQ
		}
		ins.Len = uint8(pos)
		return ins

	case 0x9B: // WAIT/FWAIT
		ins.Op = OpWAIT
		ins.Len = uint8(pos)
		return ins

	case 0x9C: // PUSHF/PUSHFD/PUSHFQ
		ins.Op = OpPUSHF
		ins.OpSize = def64Size
		ins.Len = uint8(pos)
		return ins

	case 0x9D: // POPF/POPFD/POPFQ
		ins.Op = OpPOPF
		ins.OpSize = def64Size
		ins.Len = uint8(pos)
		return ins

	case 0x9E: // SAHF
		ins.Op = OpSAHF
		ins.Len = uint8(pos)
		return ins

	case 0x9F: // LAHF
		ins.Op = OpLAHF
		ins.Len = uint8(pos)
		return ins

	// 0xA0..0xA3: MOV AL/rAX, moffs / moffs, AL/rAX
	case 0xA0, 0xA1, 0xA2, 0xA3:
		var moffs uint64
		if addrSize == 8 {
			d, ok := readU64LE(code, pos)
			if !ok {
				return Inst{}
			}
			moffs = d
			pos += 8
		} else if addrSize == 2 {
			d, ok := readU16LE(code, pos)
			if !ok {
				return Inst{}
			}
			moffs = uint64(d)
			pos += 2
		} else {
			d, ok := readU32LE(code, pos)
			if !ok {
				return Inst{}
			}
			moffs = uint64(d)
			pos += 4
		}
		sz := opSize
		if op1 == 0xA0 || op1 == 0xA2 {
			sz = 1
		}
		ins.Op = OpMOV
		ins.OpSize = sz
		ins.NumOps = 2
		memOp := Operand{Kind: OperMem, Base: RegNone, Index: RegNone, Scale: 1, Seg: seg, Size: sz, Disp: int64(moffs)}
		regOp := Operand{Kind: OperReg, Reg: RAX, Size: sz}
		if op1 == 0xA0 || op1 == 0xA1 {
			ins.Ops[0] = regOp
			ins.Ops[1] = memOp
		} else {
			ins.Ops[0] = memOp
			ins.Ops[1] = regOp
		}
		ins.Len = uint8(pos)
		return ins

	// String ops: MOVS, CMPS, STOS, LODS, SCAS
	case 0xA4:
		ins.Op = OpMOVS
		ins.OpSize = 1
		ins.Len = uint8(pos)
		return ins
	case 0xA5:
		ins.Op = OpMOVS
		ins.Len = uint8(pos)
		return ins
	case 0xA6:
		ins.Op = OpCMPS
		ins.OpSize = 1
		ins.Len = uint8(pos)
		return ins
	case 0xA7:
		ins.Op = OpCMPS
		ins.Len = uint8(pos)
		return ins
	case 0xAA:
		ins.Op = OpSTOS
		ins.OpSize = 1
		ins.Len = uint8(pos)
		return ins
	case 0xAB:
		ins.Op = OpSTOS
		ins.Len = uint8(pos)
		return ins
	case 0xAC:
		ins.Op = OpLODS
		ins.OpSize = 1
		ins.Len = uint8(pos)
		return ins
	case 0xAD:
		ins.Op = OpLODS
		ins.Len = uint8(pos)
		return ins
	case 0xAE:
		ins.Op = OpSCAS
		ins.OpSize = 1
		ins.Len = uint8(pos)
		return ins
	case 0xAF:
		ins.Op = OpSCAS
		ins.Len = uint8(pos)
		return ins

	case 0xA8: // TEST AL, imm8
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpTEST
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = Operand{Kind: OperReg, Reg: RAX, Size: 1}
		ins.Ops[1] = makeImmOp(uint64(code[pos]), 1)
		ins.Len = uint8(pos + 1)
		return ins

	case 0xA9: // TEST rAX, imm16/32
		imm, np, ok := readImmSext(code, pos, immSize, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = OpTEST
		ins.NumOps = 2
		ins.Ops[0] = Operand{Kind: OperReg, Reg: RAX, Size: opSize}
		ins.Ops[1] = makeImmOp(imm, opSize)
		ins.Len = uint8(np)
		return ins

	// 0xB0..0xB7: MOV r8, imm8
	case 0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7:
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp((op1&7)|(rexB<<3), 1, hasRex)
		ins.Ops[1] = makeImmOp(uint64(code[pos]), 1)
		ins.Len = uint8(pos + 1)
		return ins

	// 0xB8..0xBF: MOV r16/32/64, imm16/32/64
	case 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF:
		imm, np, ok := readImmSext(code, pos, opSize, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.NumOps = 2
		ins.Ops[0] = Operand{Kind: OperReg, Reg: (op1 & 7) | (rexB << 3), Size: opSize}
		ins.Ops[1] = makeImmOp(imm, opSize)
		ins.Len = uint8(np)
		return ins

	// 0xC0/0xC1: Shift/Rotate r/m, imm8 (includes SAL /6!)
	case 0xC0:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok || np >= n {
			return Inst{}
		}
		ins.Op = shiftOps[reg&7]
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0xC1:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, opSize, false)
		if !ok || np >= n {
			return Inst{}
		}
		ins.Op = shiftOps[reg&7]
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0xC2: // RET imm16
		d, ok := readU16LE(code, pos)
		if !ok {
			return Inst{}
		}
		ins.Op = OpRET
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(d), 2)
		ins.Len = uint8(pos + 2)
		return ins

	case 0xC3: // RET
		ins.Op = OpRET
		ins.OpSize = def64Size
		ins.Len = uint8(pos)
		return ins

	case 0xC6: // MOV r/m8, imm8 (reg==0)
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok || (reg&7) != 0 || np >= n {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0xC7: // MOV r/m, imm16/32 (reg==0)
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, opSize, false)
		if !ok || (reg&7) != 0 {
			return Inst{}
		}
		imm, np2, ok := readImmSext(code, np, immSize, opSize)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOV
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(imm, opSize)
		ins.Len = uint8(np2)
		return ins

	case 0xC8: // ENTER imm16, imm8
		d, ok := readU16LE(code, pos)
		if !ok || pos+2 >= n {
			return Inst{}
		}
		ins.Op = OpENTER
		ins.OpSize = def64Size
		ins.NumOps = 2
		ins.Ops[0] = makeImmOp(uint64(d), 2)
		ins.Ops[1] = makeImmOp(uint64(code[pos+2]), 1)
		ins.Len = uint8(pos + 3)
		return ins

	case 0xC9: // LEAVE
		ins.Op = OpLEAVE
		ins.OpSize = def64Size
		ins.Len = uint8(pos)
		return ins

	case 0xCA: // RETF imm16
		d, ok := readU16LE(code, pos)
		if !ok {
			return Inst{}
		}
		ins.Op = OpRETF
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(d), 2)
		ins.Len = uint8(pos + 2)
		return ins

	case 0xCB: // RETF
		ins.Op = OpRETF
		ins.OpSize = def64Size
		ins.Len = uint8(pos)
		return ins

	case 0xCC: // INT3
		ins.Op = OpINT3
		ins.Len = uint8(pos)
		return ins

	case 0xCD: // INT imm8
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpINT
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(code[pos]), 1)
		ins.Len = uint8(pos + 1)
		return ins

	case 0xCE: // INTO (32-bit)
		if is64 {
			return Inst{}
		}
		ins.Op = OpINTO
		ins.Len = uint8(pos)
		return ins

	// 0xD0..0xD3: Shift/Rotate by 1 or CL (includes SAL /6!)
	case 0xD0:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = shiftOps[reg&7]
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(1, 1)
		ins.Len = uint8(np)
		return ins

	case 0xD1:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = shiftOps[reg&7]
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(1, 1)
		ins.Len = uint8(np)
		return ins

	case 0xD2:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = shiftOps[reg&7]
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = Operand{Kind: OperReg, Reg: RCX, Size: 1}
		ins.Len = uint8(np)
		return ins

	case 0xD3:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = shiftOps[reg&7]
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = Operand{Kind: OperReg, Reg: RCX, Size: 1}
		ins.Len = uint8(np)
		return ins

	case 0xD4: // AAM imm8 (32-bit)
		if is64 || pos >= n {
			return Inst{}
		}
		ins.Op = OpAAM
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(code[pos]), 1)
		ins.Len = uint8(pos + 1)
		return ins

	case 0xD5: // AAD imm8 (32-bit)
		if is64 || pos >= n {
			return Inst{}
		}
		ins.Op = OpAAD
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(code[pos]), 1)
		ins.Len = uint8(pos + 1)
		return ins

	case 0xD6: // SALC (undocumented 32-bit)
		if is64 {
			return Inst{}
		}
		ins.Op = OpSALC
		ins.Len = uint8(pos)
		return ins

	case 0xD7: // XLAT
		ins.Op = OpXLAT
		ins.OpSize = 1
		ins.Ops[0] = Operand{Kind: OperMem, Base: RBX, Index: RegNone, Scale: 1, Seg: seg, Size: 1}
		ins.Len = uint8(pos)
		return ins

	// 0xD8..0xDF: x87 FPU escape (decode ModRM length cleanly so we can treat as X87NOP if encountered)
	case 0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD, 0xDE, 0xDF:
		_, _, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 4, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpX87NOP
		ins.Len = uint8(np)
		return ins

	// 0xE0..0xE3: LOOPNE / LOOPE / LOOP / JRCXZ
	case 0xE0:
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpLOOPNE
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int8(code[pos])), def64Size)
		ins.Len = uint8(pos + 1)
		return ins
	case 0xE1:
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpLOOPE
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int8(code[pos])), def64Size)
		ins.Len = uint8(pos + 1)
		return ins
	case 0xE2:
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpLOOP
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int8(code[pos])), def64Size)
		ins.Len = uint8(pos + 1)
		return ins
	case 0xE3:
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpJRCXZ
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int8(code[pos])), def64Size)
		ins.Len = uint8(pos + 1)
		return ins

	case 0xE8: // CALL rel32 (or rel16 if 66 in 32-bit mode)
		if !is64 && has66 {
			d, ok := readU16LE(code, pos)
			if !ok {
				return Inst{}
			}
			ins.Op = OpCALL
			ins.OpSize = 2
			ins.NumOps = 1
			ins.Ops[0] = makeRelOp(int64(int16(d)), 2)
			ins.Len = uint8(pos + 2)
			return ins
		}
		d, ok := readU32LE(code, pos)
		if !ok {
			return Inst{}
		}
		ins.Op = OpCALL
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int32(d)), def64Size)
		ins.Len = uint8(pos + 4)
		return ins

	case 0xE9: // JMP rel32 (or rel16)
		if !is64 && has66 {
			d, ok := readU16LE(code, pos)
			if !ok {
				return Inst{}
			}
			ins.Op = OpJMP
			ins.OpSize = 2
			ins.NumOps = 1
			ins.Ops[0] = makeRelOp(int64(int16(d)), 2)
			ins.Len = uint8(pos + 2)
			return ins
		}
		d, ok := readU32LE(code, pos)
		if !ok {
			return Inst{}
		}
		ins.Op = OpJMP
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int32(d)), def64Size)
		ins.Len = uint8(pos + 4)
		return ins

	case 0xEB: // JMP rel8
		if pos >= n {
			return Inst{}
		}
		ins.Op = OpJMP
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int8(code[pos])), def64Size)
		ins.Len = uint8(pos + 1)
		return ins

	// Flag instructions
	case 0xF5:
		ins.Op = OpCMC
		ins.Len = uint8(pos)
		return ins
	case 0xF8:
		ins.Op = OpCLC
		ins.Len = uint8(pos)
		return ins
	case 0xF9:
		ins.Op = OpSTC
		ins.Len = uint8(pos)
		return ins
	case 0xFC:
		ins.Op = OpCLD
		ins.Len = uint8(pos)
		return ins
	case 0xFD:
		ins.Op = OpSTD
		ins.Len = uint8(pos)
		return ins

	// Group 3: TEST / NOT / NEG / MUL / IMUL / DIV / IDIV
	case 0xF6: // 8-bit
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.OpSize = 1
		switch reg & 7 {
		case 0, 1: // TEST r/m8, imm8 (reg=1 is undocumented alias of TEST)
			if np >= n {
				return Inst{}
			}
			ins.Op = OpTEST
			ins.NumOps = 2
			ins.Ops[0] = rm
			ins.Ops[1] = makeImmOp(uint64(code[np]), 1)
			ins.Len = uint8(np + 1)
			return ins
		case 2:
			ins.Op = OpNOT
		case 3:
			ins.Op = OpNEG
		case 4:
			ins.Op = OpMUL
		case 5:
			ins.Op = OpIMUL
		case 6:
			ins.Op = OpDIV
		case 7:
			ins.Op = OpIDIV
		}
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	case 0xF7: // 16/32/64-bit
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		switch reg & 7 {
		case 0, 1: // TEST r/m, imm16/32
			imm, np2, ok := readImmSext(code, np, immSize, opSize)
			if !ok {
				return Inst{}
			}
			ins.Op = OpTEST
			ins.NumOps = 2
			ins.Ops[0] = rm
			ins.Ops[1] = makeImmOp(imm, opSize)
			ins.Len = uint8(np2)
			return ins
		case 2:
			ins.Op = OpNOT
		case 3:
			ins.Op = OpNEG
		case 4:
			ins.Op = OpMUL
		case 5:
			ins.Op = OpIMUL
		case 6:
			ins.Op = OpDIV
		case 7:
			ins.Op = OpIDIV
		}
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	// Group 4: INC / DEC r/m8
	case 0xFE:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.OpSize = 1
		switch reg & 7 {
		case 0:
			ins.Op = OpINC
		case 1:
			ins.Op = OpDEC
		default:
			return Inst{}
		}
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	// Group 5: INC / DEC / CALL r/m / JMP r/m / PUSH r/m
	case 0xFF:
		if pos >= n {
			return Inst{}
		}
		sub := (code[pos] >> 3) & 7
		rmSz := opSize
		if sub == 2 || sub == 4 || sub == 6 {
			// Indirect CALL, JMP, PUSH default to 64-bit in 64-bit mode
			rmSz = def64Size
		}
		_, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, rmSz, false)
		if !ok {
			return Inst{}
		}
		ins.OpSize = rmSz
		switch sub {
		case 0:
			ins.Op = OpINC
		case 1:
			ins.Op = OpDEC
		case 2:
			ins.Op = OpCALL
		case 4:
			ins.Op = OpJMP
		case 6:
			ins.Op = OpPUSH
		default:
			return Inst{}
		}
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins
	}

	return Inst{}
}

// decode0F handles 0F xx, 0F 38 xx, and 0F 3A xx two- and three-byte opcodes.
func decode0F(code []byte, pos int, is64 bool, has66 bool, rep uint8, seg uint8,
	hasRex bool, rexW, rexR, rexX, rexB uint8, opSize, addrSize, def64Size uint8, ins Inst) Inst {
	n := len(code)
	if pos >= n {
		return Inst{}
	}
	op2 := code[pos]
	pos++

	switch op2 {
	case 0x05: // SYSCALL
		ins.Op = OpSYSCALL
		ins.Len = uint8(pos)
		return ins

	case 0x0B: // UD2
		ins.Op = OpUD2
		ins.Len = uint8(pos)
		return ins

	case 0x01: // RDTSCP (0F 01 F9) / XGETBV (0F 01 D0) / other system
		if pos >= n {
			return Inst{}
		}
		b3 := code[pos]
		if b3 == 0xD0 {
			ins.Op = OpXGETBV
			ins.Len = uint8(pos + 1)
			return ins
		}
		if b3 == 0xF9 {
			ins.Op = OpRDTSCP
			ins.Len = uint8(pos + 1)
			return ins
		}
		_, _, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpNOP
		ins.Len = uint8(np)
		return ins

	case 0x0D, 0x18: // PREFETCHW / PREFETCHx
		_, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPREFETCH
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	// Multi-byte NOPs (0F 19..1F)
	case 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F:
		_, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpNOP
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	case 0x31: // RDTSC
		ins.Op = OpRDTSC
		ins.Len = uint8(pos)
		return ins

	case 0x34: // SYSENTER
		ins.Op = OpSYSENTER
		ins.Len = uint8(pos)
		return ins

	// 0F 38 xx three-byte escape (SSE/SSSE3/BMI)
	case 0x38:
		if pos >= n {
			return Inst{}
		}
		op3 := code[pos]
		pos++
		switch op3 {
		case 0xF0, 0xF1: // MOVBE
			reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
			if !ok {
				return Inst{}
			}
			ins.Op = OpMOV
			ins.NumOps = 2
			if op3 == 0xF0 {
				ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
				ins.Ops[1] = rm
			} else {
				ins.Ops[0] = rm
				ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
			}
			ins.Len = uint8(np)
			return ins
		default:
			// Generic ModRM SSE/SSSE3/SSE4.1 instruction (preserve length for safe skip if needed)
			reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
			if !ok {
				return Inst{}
			}
			ins.Op = OpNOP
			ins.NumOps = 2
			ins.Ops[0] = makeXMMOp(reg, 16)
			ins.Ops[1] = rm
			ins.Len = uint8(np)
			return ins
		}

	// 0F 3A xx three-byte escape (all have ModRM + imm8)
	case 0x3A:
		if pos >= n {
			return Inst{}
		}
		pos++ // op3
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok || np >= n {
			return Inst{}
		}
		ins.Op = OpNOP
		ins.NumOps = 3
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Ops[2] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	// 0F 40..4F: CMOVcc r, r/m
	case 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
		0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F:
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpCMOVCC
		ins.CC = op2 & 0xF
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	// 0F 80..8F: Jcc rel32 (or rel16 in 32-bit with 66)
	case 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
		0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F:
		if !is64 && has66 {
			d, ok := readU16LE(code, pos)
			if !ok {
				return Inst{}
			}
			ins.Op = OpJCC
			ins.CC = op2 & 0xF
			ins.OpSize = 2
			ins.NumOps = 1
			ins.Ops[0] = makeRelOp(int64(int16(d)), 2)
			ins.Len = uint8(pos + 2)
			return ins
		}
		d, ok := readU32LE(code, pos)
		if !ok {
			return Inst{}
		}
		ins.Op = OpJCC
		ins.CC = op2 & 0xF
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeRelOp(int64(int32(d)), def64Size)
		ins.Len = uint8(pos + 4)
		return ins

	// 0F 90..9F: SETcc r/m8
	case 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
		0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F:
		_, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpSETCC
		ins.CC = op2 & 0xF
		ins.OpSize = 1
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	case 0xA0: // PUSH FS
		ins.Op = OpPUSHSEG
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(SegFS), def64Size)
		ins.Len = uint8(pos)
		return ins
	case 0xA1: // POP FS
		ins.Op = OpPOPSEG
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(SegFS), def64Size)
		ins.Len = uint8(pos)
		return ins
	case 0xA8: // PUSH GS
		ins.Op = OpPUSHSEG
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(SegGS), def64Size)
		ins.Len = uint8(pos)
		return ins
	case 0xA9: // POP GS
		ins.Op = OpPOPSEG
		ins.OpSize = def64Size
		ins.NumOps = 1
		ins.Ops[0] = makeImmOp(uint64(SegGS), def64Size)
		ins.Len = uint8(pos)
		return ins

	case 0xA2: // CPUID
		ins.Op = OpCPUID
		ins.Len = uint8(pos)
		return ins

	case 0xA3: // BT r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpBT
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xA4: // SHLD r/m, r, imm8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok || np >= n {
			return Inst{}
		}
		ins.Op = OpSHLD
		ins.NumOps = 3
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[2] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0xA5: // SHLD r/m, r, CL
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpSHLD
		ins.NumOps = 3
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[2] = Operand{Kind: OperReg, Reg: RCX, Size: 1}
		ins.Len = uint8(np)
		return ins

	case 0xAB: // BTS r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpBTS
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xAC: // SHRD r/m, r, imm8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok || np >= n {
			return Inst{}
		}
		ins.Op = OpSHRD
		ins.NumOps = 3
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[2] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0xAD: // SHRD r/m, r, CL
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpSHRD
		ins.NumOps = 3
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[2] = Operand{Kind: OperReg, Reg: RCX, Size: 1}
		ins.Len = uint8(np)
		return ins

	case 0xAE: // LFENCE/MFENCE/SFENCE/LDMXCSR/STMXCSR/FXSAVE/FXRSTOR/CLFLUSH
		if pos >= n {
			return Inst{}
		}
		modrm := code[pos]
		if (modrm >> 6) == 3 {
			ins.Op = OpFENCE
			ins.Len = uint8(pos + 1)
			return ins
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 4, false)
		if !ok {
			return Inst{}
		}
		switch reg & 7 {
		case 0:
			ins.Op = OpFXSAVE
		case 1:
			ins.Op = OpFXRSTOR
		case 2:
			ins.Op = OpLDMXCSR
		case 3:
			ins.Op = OpSTMXCSR
		default:
			ins.Op = OpFENCE
		}
		ins.NumOps = 1
		ins.Ops[0] = rm
		ins.Len = uint8(np)
		return ins

	case 0xAF: // IMUL r, r/m
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpIMUL
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xB0: // CMPXCHG r/m8, r8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpCMPXCHG
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, 1, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xB1: // CMPXCHG r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpCMPXCHG
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xB3: // BTR r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpBTR
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xB6: // MOVZX r, r/m8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVZX
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xB7: // MOVZX r, r/m16
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 2, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVZX
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xB8: // POPCNT (with F3 prefix)
		if rep == RepE {
			reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
			if !ok {
				return Inst{}
			}
			ins.Op = OpPOPCNT
			ins.Rep = RepNone
			ins.NumOps = 2
			ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
			ins.Ops[1] = rm
			ins.Len = uint8(np)
			return ins
		}
		return Inst{}

	case 0xBA: // Group 8: BT/BTS/BTR/BTC r/m, imm8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, opSize, false)
		if !ok || np >= n {
			return Inst{}
		}
		switch reg & 7 {
		case 4:
			ins.Op = OpBT
		case 5:
			ins.Op = OpBTS
		case 6:
			ins.Op = OpBTR
		case 7:
			ins.Op = OpBTC
		default:
			return Inst{}
		}
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0xBB: // BTC r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpBTC
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xBC: // BSF / TZCNT (F3)
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		if rep == RepE {
			ins.Op = OpTZCNT
			ins.Rep = RepNone
		} else {
			ins.Op = OpBSF
		}
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xBD: // BSR / LZCNT (F3)
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		if rep == RepE {
			ins.Op = OpLZCNT
			ins.Rep = RepNone
		} else {
			ins.Op = OpBSR
		}
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xBE: // MOVSX r, r/m8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVSX
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xBF: // MOVSX r, r/m16
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 2, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVSX
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xC0: // XADD r/m8, r8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 1, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpXADD
		ins.OpSize = 1
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, 1, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xC1: // XADD r/m, r
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, opSize, false)
		if !ok {
			return Inst{}
		}
		ins.Op = OpXADD
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeRegOp(reg, opSize, hasRex)
		ins.Len = uint8(np)
		return ins

	case 0xC7: // CMPXCHG8B / CMPXCHG16B / RDRAND / RDSEED
		sz := uint8(8)
		if rexW != 0 {
			sz = 16
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, sz, false)
		if !ok {
			return Inst{}
		}
		if (reg & 7) == 1 && rm.Kind == OperMem {
			ins.Op = OpCMPXCHG8B
			ins.OpSize = sz
			ins.NumOps = 1
			ins.Ops[0] = rm
			ins.Len = uint8(np)
			return ins
		}
		ins.Op = OpNOP
		ins.Len = uint8(np)
		return ins

	// 0F C8..CF: BSWAP r32/r64
	case 0xC8, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xCE, 0xCF:
		bsz := opSize
		if bsz == 2 {
			// BSWAP with 66h prefix operates on 16-bit (undefined/zeros low 16 on Intel)
			bsz = 2
		}
		ins.Op = OpBSWAP
		ins.OpSize = bsz
		ins.NumOps = 1
		ins.Ops[0] = Operand{Kind: OperReg, Reg: (op2 & 7) | (rexB << 3), Size: bsz}
		ins.Len = uint8(pos)
		return ins

	// Basic SSE moves & logicals used by MSVC/Go/VMP memcpy/memset/strlen
	case 0x10, 0x11: // MOVUPS (none) / MOVSS (F3) / MOVSD (F2) / MOVUPD (66)
		rmSz := uint8(16)
		op := OpMOVUPS
		if rep == RepE {
			op = OpMOVSS
			rmSz = 4
			ins.Rep = RepNone
		} else if rep == RepNE {
			op = OpMOVSD
			rmSz = 8
			ins.Rep = RepNone
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, rmSz, true)
		if !ok {
			return Inst{}
		}
		ins.Op = op
		ins.OpSize = rmSz
		ins.NumOps = 2
		if op2 == 0x10 {
			ins.Ops[0] = makeXMMOp(reg, rmSz)
			ins.Ops[1] = rm
		} else {
			ins.Ops[0] = rm
			ins.Ops[1] = makeXMMOp(reg, rmSz)
		}
		ins.Len = uint8(np)
		return ins

	case 0x28, 0x29: // MOVAPS / MOVAPD
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVAPS
		ins.OpSize = 16
		ins.NumOps = 2
		if op2 == 0x28 {
			ins.Ops[0] = makeXMMOp(reg, 16)
			ins.Ops[1] = rm
		} else {
			ins.Ops[0] = rm
			ins.Ops[1] = makeXMMOp(reg, 16)
		}
		ins.Len = uint8(np)
		return ins

	case 0x6F, 0x7F: // MOVDQU (F3) / MOVDQA (66) / MOVQ (none)
		rmSz := uint8(16)
		op := OpMOVDQA
		if rep == RepE {
			op = OpMOVDQU
			ins.Rep = RepNone
		} else if !has66 {
			op = OpMOVQ
			rmSz = 8
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, rmSz, true)
		if !ok {
			return Inst{}
		}
		ins.Op = op
		ins.OpSize = rmSz
		ins.NumOps = 2
		if op2 == 0x6F {
			ins.Ops[0] = makeXMMOp(reg, rmSz)
			ins.Ops[1] = rm
		} else {
			ins.Ops[0] = rm
			ins.Ops[1] = makeXMMOp(reg, rmSz)
		}
		ins.Len = uint8(np)
		return ins

	case 0x6E: // MOVD / MOVQ xmm, r/m32/64
		rmSz := uint8(4)
		op := OpMOVD
		if rexW != 0 {
			rmSz = 8
			op = OpMOVQ
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, rmSz, false)
		if !ok {
			return Inst{}
		}
		ins.Op = op
		ins.OpSize = rmSz
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x7E: // MOVD/MOVQ r/m32/64, xmm (66) OR MOVQ xmm, xmm/m64 (F3)
		if rep == RepE {
			ins.Rep = RepNone
			reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 8, true)
			if !ok {
				return Inst{}
			}
			ins.Op = OpMOVQ
			ins.OpSize = 8
			ins.NumOps = 2
			ins.Ops[0] = makeXMMOp(reg, 16)
			ins.Ops[1] = rm
			ins.Len = uint8(np)
			return ins
		}
		rmSz := uint8(4)
		op := OpMOVD
		if rexW != 0 {
			rmSz = 8
			op = OpMOVQ
		}
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, rmSz, false)
		if !ok {
			return Inst{}
		}
		ins.Op = op
		ins.OpSize = rmSz
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeXMMOp(reg, 16)
		ins.Len = uint8(np)
		return ins

	case 0xD6: // MOVQ xmm/m64, xmm (66 0F D6)
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 8, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVQ
		ins.OpSize = 8
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeXMMOp(reg, 16)
		ins.Len = uint8(np)
		return ins

	case 0x57, 0xEF: // XORPS / PXOR
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPXOR
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x56, 0xEB: // ORPS / POR
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPOR
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x54, 0xDB: // ANDPS / PAND
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPAND
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x55, 0xDF: // ANDNPS / PANDN
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPANDN
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x74: // PCMPEQB
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPCMPEQB
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x76: // PCMPEQD
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPCMPEQD
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0xD7: // PMOVMSKB r32/64, xmm
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPMOVMSKB
		ins.NumOps = 2
		ins.Ops[0] = makeRegOp(reg, opSize, hasRex)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x70: // PSHUFD xmm, xmm/m128, imm8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok || np >= n {
			return Inst{}
		}
		ins.Op = OpPSHUFD
		ins.OpSize = 16
		ins.NumOps = 3
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Ops[2] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0x60: // PUNPCKLBW
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPUNPCKLBW
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x61: // PUNPCKLWD
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpPUNPCKLWD
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x73: // PSRLQ / PSRLDQ / PSLLQ / PSLLDQ xmm, imm8
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, 0, rexX, rexB, 16, true)
		if !ok || np >= n {
			return Inst{}
		}
		switch reg & 7 {
		case 2:
			ins.Op = OpPSRLQ
		case 3:
			ins.Op = OpPSRLDQ
		case 6:
			ins.Op = OpPSLLQ
		case 7:
			ins.Op = OpPSLLDQ
		default:
			ins.Op = OpNOP
		}
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeImmOp(uint64(code[np]), 1)
		ins.Len = uint8(np + 1)
		return ins

	case 0x12, 0x13, 0x14, 0x15, 0x16, 0x17: // MOVLPS/MOVHPS/UNPCKLPS/UNPCKHPS
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpNOP
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x62, 0x6C, 0x6D, 0xD4, 0xD5: // PUNPCKLDQ / PUNPCKLQDQ / PUNPCKHQDQ / PADDQ / PMULLW
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpNOP
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x51, 0x52, 0x53, 0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F,
		0x2A, 0x2C, 0x2D, 0x2E, 0x2F, 0xC2: // SSE scalar/packed FP arithmetic & conversions (MULSS/ADDSS/SUBSS/DIVSS/COMISS/CVT*/CMPSS)
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		if op2 == 0xC2 {
			if np >= n {
				return Inst{}
			}
			np++
		}
		ins.Op = OpNOP
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = makeXMMOp(reg, 16)
		ins.Ops[1] = rm
		ins.Len = uint8(np)
		return ins

	case 0x77: // EMMS
		ins.Op = OpNOP
		ins.Len = uint8(pos)
		return ins

	case 0x2B, 0xE7: // MOVNTPS / MOVNTDQ
		reg, rm, np, ok := parseModRM(code, pos, is64, addrSize, seg, hasRex, rexR, rexX, rexB, 16, true)
		if !ok {
			return Inst{}
		}
		ins.Op = OpMOVDQU
		ins.OpSize = 16
		ins.NumOps = 2
		ins.Ops[0] = rm
		ins.Ops[1] = makeXMMOp(reg, 16)
		ins.Len = uint8(np)
		return ins
	}

	return Inst{}
}

const (
	decodeCacheBits = 16 // 65536 direct-mapped slots
	decodeCacheSize = 1 << decodeCacheBits
	decodeCacheMask = decodeCacheSize - 1
)

type decodeSlot struct {
	rva uint32
	gen uint32
	ins Inst
}

// DecodeCache is a bounded, O(1) direct-mapped instruction cache over a PE image.
// - Shared caches created via NewDecodeCache use lock-free atomic pointers (~512 KB fixed table,
//   100% goroutine-safe and zero allocations on cache hit).
// - Private single-threaded caches created via newFastDecodeCache (used by WinEnv) use a flat
//   contiguous array (~6.2 MB fixed, zero heap allocations and zero struct copies on hit).
type DecodeCache struct {
	imgBase     uint64
	is64        bool
	mem         []byte
	fastMode    bool
	fastGen     uint32
	fastSlots   []decodeSlot
	atomicSlots []atomic.Pointer[decodeSlot]
	pageGen     []uint32
	curGen      atomic.Uint32
}

// NewDecodeCache creates a low-RAM (~512 KB), goroutine-safe direct-mapped decode cache over img.Mem.
func NewDecodeCache(img *pe.Image) *DecodeCache {
	if img == nil {
		return &DecodeCache{}
	}
	return newDecodeCacheFromSlice(img.ImageBase, img.Is64, img.Mem)
}

func newDecodeCacheFromSlice(imgBase uint64, is64 bool, mem []byte) *DecodeCache {
	n := len(mem)
	numPages := (n + 0xFFF) >> 12
	if numPages == 0 {
		numPages = 1
	}
	c := &DecodeCache{
		imgBase:     imgBase,
		is64:        is64,
		mem:         mem,
		atomicSlots: make([]atomic.Pointer[decodeSlot], decodeCacheSize),
		pageGen:     make([]uint32, numPages),
	}
	c.curGen.Store(1)
	return c
}

// newFastDecodeCache creates a single-threaded contiguous direct-mapped decode cache (~6.2 MB)
// for hot emulation loops like WinEnv.RunToOEP (zero heap allocations and zero Inst copies on hit).
func newFastDecodeCache(imgBase uint64, is64 bool, mem []byte) *DecodeCache {
	n := len(mem)
	numPages := (n + 0xFFF) >> 12
	if numPages == 0 {
		numPages = 1
	}
	c := &DecodeCache{
		imgBase:   imgBase,
		is64:      is64,
		mem:       mem,
		fastMode:  true,
		fastGen:   1,
		fastSlots: make([]decodeSlot, decodeCacheSize),
		pageGen:   make([]uint32, numPages),
	}
	c.curGen.Store(1)
	return c
}

// decodePtrAt returns a pointer directly into the cache slot (zero 88-byte Inst copy!).
// Safe for single-threaded fastMode caches and immutable-slot atomic caches.
func (c *DecodeCache) decodePtrAt(va uint64) *Inst {
	off := va - c.imgBase
	if va < c.imgBase || off >= uint64(len(c.mem)) {
		return nil
	}
	rva := uint32(off)
	slot := rva & decodeCacheMask

	if c.fastMode {
		gen := c.fastGen
		e := &c.fastSlots[slot]
		if e.gen == gen && e.rva == rva {
			if e.ins.Op == OpInvalid {
				return nil
			}
			return &e.ins
		}
		ins := Decode(c.mem[off:], c.is64)
		e.rva = rva
		e.gen = gen
		e.ins = ins
		p0 := int(rva >> 12)
		if p0 < len(c.pageGen) {
			c.pageGen[p0] = gen
		}
		if end := int(rva) + int(ins.Len); end > 0 {
			p1 := (end - 1) >> 12
			if p1 != p0 && p1 < len(c.pageGen) {
				c.pageGen[p1] = gen
			}
		}
		if ins.Op == OpInvalid {
			return nil
		}
		return &e.ins
	}

	gen := c.curGen.Load()
	if e := c.atomicSlots[slot].Load(); e != nil && e.gen == gen && e.rva == rva {
		if e.ins.Op == OpInvalid {
			return nil
		}
		return &e.ins
	}
	ins := Decode(c.mem[off:], c.is64)
	ns := &decodeSlot{rva: rva, gen: gen, ins: ins}
	c.atomicSlots[slot].Store(ns)
	if ins.Op == OpInvalid {
		return nil
	}
	return &ns.ins
}

// DecodeAt returns the decoded instruction at va, populating the direct-mapped cache on miss.
func (c *DecodeCache) DecodeAt(va uint64) (Inst, bool) {
	if p := c.decodePtrAt(va); p != nil {
		return *p, true
	}
	return Inst{}, false
}

// InvalidateRange invalidates cached instructions overlapping [va, va+size).
func (c *DecodeCache) InvalidateRange(va uint64, size uint64) {
	if va < c.imgBase || size == 0 {
		return
	}
	off := va - c.imgBase
	n := uint64(len(c.mem))
	if off >= n {
		return
	}
	lo := uint64(0)
	if off > 14 {
		lo = off - 14
	}
	hi := off + size
	if hi > n {
		hi = n
	}
	if c.fastMode {
		gen := c.fastGen
		pLo := int(lo >> 12)
		pHi := int((hi - 1) >> 12)
		anyCached := false
		for p := pLo; p <= pHi && p < len(c.pageGen); p++ {
			if c.pageGen[p] == gen {
				anyCached = true
				break
			}
		}
		if !anyCached {
			return
		}
		if hi-lo >= decodeCacheSize {
			c.InvalidateAll()
			return
		}
		for i := lo; i < hi; i++ {
			slot := uint32(i) & decodeCacheMask
			if c.fastSlots[slot].rva == uint32(i) {
				c.fastSlots[slot].gen = 0
			}
		}
		return
	}
	if hi-lo >= decodeCacheSize {
		c.InvalidateAll()
		return
	}
	for i := lo; i < hi; i++ {
		slot := uint32(i) & decodeCacheMask
		if e := c.atomicSlots[slot].Load(); e != nil && e.rva == uint32(i) {
			c.atomicSlots[slot].Store(nil)
		}
	}
}

// InvalidateAll invalidates every entry in O(1) by bumping generation counter.
func (c *DecodeCache) InvalidateAll() {
	if c.fastMode {
		c.fastGen++
		if c.fastGen == 0 {
			clear(c.fastSlots)
			clear(c.pageGen)
			c.fastGen = 1
		}
		return
	}
	next := c.curGen.Add(1)
	if next == 0 {
		for i := range c.atomicSlots {
			c.atomicSlots[i].Store(nil)
		}
		c.curGen.Store(1)
	}
}
