package x86

import (
	"encoding/binary"
	"fmt"
	"math/bits"

	"github.com/notsnakesilent/VMPStatic/pe"
)

// parityTable[b] == FlagPF iff popcount(b) is even.
var parityTable [256]uint64

func init() {
	for i := 0; i < 256; i++ {
		if bits.OnesCount8(uint8(i))%2 == 0 {
			parityTable[i] = FlagPF
		}
	}
}

type MemRegion struct {
	Base uint64
	Data []byte
	RO   bool
}

type CPU struct {
	Is64   bool
	Regs   [16]uint64
	XMM    [16][2]uint64
	RIP    uint64
	Flags  uint64 // RFLAGS (bit 0=CF, 2=PF, 4=AF, 6=ZF, 7=SF, 10=DF, 11=OF)
	FSBase uint64
	GSBase uint64
	Steps  uint64

	// Fast memory regions (flat slices — checked linearly, image+stack first!)
	ImgBase   uint64
	ImgMem    []byte // alias or copy of PE image Mem
	ImgRO     bool   // when true, writes to ImgMem are skipped after OnMemWrite (safe for parallel read-only workers)
	StackBase uint64
	StackMem  []byte
	Extra     []MemRegion

	Cache *DecodeCache

	// Optional fast hooks (nil when unused — single nil check in Step!)
	OnBranch    func(cpu *CPU, ins Inst, target uint64) bool           // return true if handled
	OnExternal  func(cpu *CPU, target uint64) bool                     // called on JMP/CALL/RET outside ImgBase..ImgEnd
	OnMemWrite  func(cpu *CPU, addr uint64, size uint8, val uint64)    // fires before writing memory
	OnMemRead   func(cpu *CPU, addr uint64, size uint8) (uint64, bool) // optional override
	OnStep      func(cpu *CPU, pc uint64, ins Inst) bool               // return false to stop Run()
	OnSyscall   func(cpu *CPU, ins Inst) bool                          // optional SYSCALL/SYSENTER/INT handler
	onImgWrite  func(rva uint32, size uint8, val uint64)               // fast WinEnv-only image-write hook (zero overhead on stack writes!)
	onFastBr    func(target uint64) bool                               // fast WinEnv-only branch hook (avoids copying 88B Inst!)
	fastBrRange [2]uint64                                              // [lo, hi): skip onFastBr for intra-VMP branches inside [lo, hi)!

	tscCounter uint64
}

// NewCPU initializes a concrete x86/x64 CPU mapped over img (optionally cloning img.Mem)
// with a lightweight 64 KB stack and nil DecodeCache (callers can attach a shared DecodeCache
// or WinEnv attaches a dedicated fast cache, avoiding per-CPU memory bloat).
func NewCPU(img *pe.Image, cloneImage bool) *CPU {
	c := &CPU{
		Flags:      0x202, // reserved bit 1 + IF
		tscCounter: 0x100000,
	}
	if img != nil {
		c.Is64 = img.Is64
		c.ImgBase = img.ImageBase
		if cloneImage {
			c.ImgMem = make([]byte, len(img.Mem))
			copy(c.ImgMem, img.Mem)
		} else {
			c.ImgMem = img.Mem
		}
		c.RIP = img.ImageBase + uint64(img.EntryPoint)
	}
	const stackSize = 0x10000 // 64 KB default stack (WinEnv allocates 1 MB)
	c.StackMem = make([]byte, stackSize)
	if c.Is64 {
		c.StackBase = 0x00000000_70000000
		if img != nil && c.StackBase < c.ImgBase+uint64(len(c.ImgMem)) && c.StackBase+stackSize > c.ImgBase {
			c.StackBase = 0x00000000_20000000
		}
		c.Regs[RSP] = c.StackBase + stackSize - 0x2000
	} else {
		c.StackBase = 0x10000000
		if img != nil && c.StackBase < c.ImgBase+uint64(len(c.ImgMem)) && c.StackBase+stackSize > c.ImgBase {
			c.StackBase = 0x28000000
		}
		c.Regs[RSP] = c.StackBase + stackSize - 0x2000
	}
	return c
}

// AddRegion maps an additional flat memory region into CPU's address space.
func (c *CPU) AddRegion(base uint64, data []byte, ro bool) {
	c.Extra = append(c.Extra, MemRegion{Base: base, Data: data, RO: ro})
}

func (c *CPU) ptrSize() uint8 {
	if c.Is64 {
		return 8
	}
	return 4
}

func (c *CPU) addrMask(a uint64) uint64 {
	if c.Is64 {
		return a
	}
	return uint64(uint32(a))
}

func (c *CPU) resolveSlice(addr uint64, n int) ([]byte, bool, bool) {
	// Fast path 1: stack (hot for VM & push/pop)
	if len(c.StackMem) > 0 && addr >= c.StackBase {
		off := addr - c.StackBase
		if off+uint64(n) <= uint64(len(c.StackMem)) && off <= uint64(len(c.StackMem)) {
			return c.StackMem[off : off+uint64(n)], false, false
		}
	}
	// Fast path 2: PE image
	if len(c.ImgMem) > 0 && addr >= c.ImgBase {
		off := addr - c.ImgBase
		if off+uint64(n) <= uint64(len(c.ImgMem)) && off <= uint64(len(c.ImgMem)) {
			return c.ImgMem[off : off+uint64(n)], c.ImgRO, true
		}
	}
	// Extra regions (heap, TEB/PEB, synthetic DLLs, raw file view, etc.)
	for i := range c.Extra {
		r := &c.Extra[i]
		if addr >= r.Base {
			off := addr - r.Base
			if off+uint64(n) <= uint64(len(r.Data)) && off <= uint64(len(r.Data)) {
				return r.Data[off : off+uint64(n)], r.RO, false
			}
		}
	}
	return nil, false, false
}

func (c *CPU) ReadBytes(addr uint64, n int) ([]byte, bool) {
	addr = c.addrMask(addr)
	s, _, _ := c.resolveSlice(addr, n)
	if s == nil {
		return nil, false
	}
	return s, true
}

func (c *CPU) WriteBytes(addr uint64, data []byte) bool {
	addr = c.addrMask(addr)
	s, ro, isImg := c.resolveSlice(addr, len(data))
	if s == nil {
		return false
	}
	if ro {
		return true
	}
	copy(s, data)
	if isImg && c.Cache != nil {
		c.Cache.InvalidateRange(addr, uint64(len(data)))
	}
	return true
}

func (c *CPU) ReadMem(addr uint64, size uint8) (uint64, bool) {
	if !c.Is64 {
		addr = uint64(uint32(addr))
	}
	if c.OnMemRead != nil {
		if v, ok := c.OnMemRead(c, addr, size); ok {
			return v, true
		}
	}
	// Inline fast path 1: StackMem (over 70% of all memory traffic in VMP VM!)
	if off := addr - c.StackBase; off < uint64(len(c.StackMem)) && off+uint64(size) <= uint64(len(c.StackMem)) {
		s := c.StackMem[off:]
		switch size {
		case 8:
			return binary.LittleEndian.Uint64(s), true
		case 4:
			return uint64(binary.LittleEndian.Uint32(s)), true
		case 1:
			return uint64(s[0]), true
		case 2:
			return uint64(binary.LittleEndian.Uint16(s)), true
		default:
			return 0, false
		}
	}
	// Inline fast path 2: ImgMem
	if off := addr - c.ImgBase; off < uint64(len(c.ImgMem)) && off+uint64(size) <= uint64(len(c.ImgMem)) {
		s := c.ImgMem[off:]
		switch size {
		case 8:
			return binary.LittleEndian.Uint64(s), true
		case 4:
			return uint64(binary.LittleEndian.Uint32(s)), true
		case 1:
			return uint64(s[0]), true
		case 2:
			return uint64(binary.LittleEndian.Uint16(s)), true
		default:
			return 0, false
		}
	}
	// Extra regions (heap, TEB/PEB, synthetic DLLs, raw file view)
	for i := range c.Extra {
		r := &c.Extra[i]
		if off := addr - r.Base; off < uint64(len(r.Data)) && off+uint64(size) <= uint64(len(r.Data)) {
			s := r.Data[off:]
			switch size {
			case 8:
				return binary.LittleEndian.Uint64(s), true
			case 4:
				return uint64(binary.LittleEndian.Uint32(s)), true
			case 1:
				return uint64(s[0]), true
			case 2:
				return uint64(binary.LittleEndian.Uint16(s)), true
			default:
				return 0, false
			}
		}
	}
	return 0, false
}

func (c *CPU) WriteMem(addr uint64, size uint8, val uint64) bool {
	if !c.Is64 {
		addr = uint64(uint32(addr))
	}
	if c.OnMemWrite != nil {
		c.OnMemWrite(c, addr, size, val)
	}
	// Inline fast path 1: StackMem (never needs cache invalidation or image write tracking!)
	if off := addr - c.StackBase; off < uint64(len(c.StackMem)) && off+uint64(size) <= uint64(len(c.StackMem)) {
		s := c.StackMem[off:]
		switch size {
		case 8:
			binary.LittleEndian.PutUint64(s, val)
		case 4:
			binary.LittleEndian.PutUint32(s, uint32(val))
		case 1:
			s[0] = byte(val)
		case 2:
			binary.LittleEndian.PutUint16(s, uint16(val))
		default:
			return false
		}
		return true
	}
	// Inline fast path 2: ImgMem
	if off := addr - c.ImgBase; off < uint64(len(c.ImgMem)) && off+uint64(size) <= uint64(len(c.ImgMem)) {
		if c.onImgWrite != nil {
			c.onImgWrite(uint32(off), size, val)
		}
		if c.ImgRO {
			return true
		}
		s := c.ImgMem[off:]
		switch size {
		case 8:
			binary.LittleEndian.PutUint64(s, val)
		case 4:
			binary.LittleEndian.PutUint32(s, uint32(val))
		case 1:
			s[0] = byte(val)
		case 2:
			binary.LittleEndian.PutUint16(s, uint16(val))
		default:
			return false
		}
		if c.Cache != nil {
			c.Cache.InvalidateRange(addr, uint64(size))
		}
		return true
	}
	// Extra regions
	for i := range c.Extra {
		r := &c.Extra[i]
		if off := addr - r.Base; off < uint64(len(r.Data)) && off+uint64(size) <= uint64(len(r.Data)) {
			if r.RO {
				return true
			}
			s := r.Data[off:]
			switch size {
			case 8:
				binary.LittleEndian.PutUint64(s, val)
			case 4:
				binary.LittleEndian.PutUint32(s, uint32(val))
			case 1:
				s[0] = byte(val)
			case 2:
				binary.LittleEndian.PutUint16(s, uint16(val))
			default:
				return false
			}
			return true
		}
	}
	return false
}

func (c *CPU) readXMM(addr uint64, size uint8) ([2]uint64, bool) {
	addr = c.addrMask(addr)
	s, _, _ := c.resolveSlice(addr, int(size))
	if s == nil {
		return [2]uint64{}, false
	}
	var out [2]uint64
	switch size {
	case 4:
		out[0] = uint64(binary.LittleEndian.Uint32(s))
	case 8:
		out[0] = binary.LittleEndian.Uint64(s)
	case 16:
		out[0] = binary.LittleEndian.Uint64(s[0:8])
		out[1] = binary.LittleEndian.Uint64(s[8:16])
	default:
		return out, false
	}
	return out, true
}

func (c *CPU) writeXMM(addr uint64, size uint8, v [2]uint64) bool {
	addr = c.addrMask(addr)
	if c.OnMemWrite != nil {
		c.OnMemWrite(c, addr, size, v[0])
	}
	s, ro, isImg := c.resolveSlice(addr, int(size))
	if s == nil {
		return false
	}
	if ro {
		return true
	}
	switch size {
	case 4:
		binary.LittleEndian.PutUint32(s, uint32(v[0]))
	case 8:
		binary.LittleEndian.PutUint64(s, v[0])
	case 16:
		binary.LittleEndian.PutUint64(s[0:8], v[0])
		binary.LittleEndian.PutUint64(s[8:16], v[1])
	default:
		return false
	}
	if isImg && c.Cache != nil {
		c.Cache.InvalidateRange(addr, uint64(size))
	}
	return true
}

func (c *CPU) ReadReg(reg uint8, size uint8) uint64 {
	if reg >= AH && reg <= BH {
		return (c.Regs[reg-AH] >> 8) & 0xFF
	}
	v := c.Regs[reg&15]
	switch size {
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

func (c *CPU) WriteReg(reg uint8, size uint8, val uint64) {
	if reg >= AH && reg <= BH {
		idx := reg - AH
		c.Regs[idx] = (c.Regs[idx] &^ 0xFF00) | ((val & 0xFF) << 8)
		return
	}
	idx := reg & 15
	switch size {
	case 1:
		c.Regs[idx] = (c.Regs[idx] &^ 0xFF) | (val & 0xFF)
	case 2:
		c.Regs[idx] = (c.Regs[idx] &^ 0xFFFF) | (val & 0xFFFF)
	case 4:
		// In x86-64 (and 32-bit mode), writing a 32-bit GPR zero-extends to 64 bits!
		c.Regs[idx] = val & 0xFFFFFFFF
	default:
		if c.Is64 {
			c.Regs[idx] = val
		} else {
			c.Regs[idx] = val & 0xFFFFFFFF
		}
	}
}

func (c *CPU) EvalCC(cc uint8) bool {
	f := c.Flags
	cf := (f & FlagCF) != 0
	pf := (f & FlagPF) != 0
	zf := (f & FlagZF) != 0
	sf := (f & FlagSF) != 0
	of := (f & FlagOF) != 0
	switch cc & 0xF {
	case CC_O:
		return of
	case CC_NO:
		return !of
	case CC_B:
		return cf
	case CC_AE:
		return !cf
	case CC_E:
		return zf
	case CC_NE:
		return !zf
	case CC_BE:
		return cf || zf
	case CC_A:
		return !cf && !zf
	case CC_S:
		return sf
	case CC_NS:
		return !sf
	case CC_P:
		return pf
	case CC_NP:
		return !pf
	case CC_L:
		return sf != of
	case CC_GE:
		return sf == of
	case CC_LE:
		return zf || (sf != of)
	case CC_G:
		return !zf && (sf == of)
	}
	return false
}

func (c *CPU) CalcEA(op Operand, nextPC uint64) uint64 {
	var ea uint64
	if op.RIPRel {
		ea = uint64(int64(nextPC) + op.Disp)
	} else {
		if op.Base != RegNone {
			ea += c.Regs[op.Base&15]
		}
		if op.Index != RegNone {
			ea += c.Regs[op.Index&15] * uint64(op.Scale)
		}
		ea = uint64(int64(ea) + op.Disp)
	}
	if !c.Is64 {
		ea &= 0xFFFFFFFF
	}
	switch op.Seg {
	case SegFS:
		ea += c.FSBase
	case SegGS:
		ea += c.GSBase
	}
	if !c.Is64 {
		ea &= 0xFFFFFFFF
	}
	return ea
}

func (c *CPU) calcEAWithAddrSize(op *Operand, nextPC uint64, addrSize uint8) uint64 {
	var ea uint64
	if op.RIPRel {
		ea = uint64(int64(nextPC) + op.Disp)
	} else {
		if op.Base != RegNone {
			ea += c.Regs[op.Base&15]
		}
		if op.Index != RegNone {
			ea += c.Regs[op.Index&15] * uint64(op.Scale)
		}
		ea = uint64(int64(ea) + op.Disp)
	}
	if addrSize == 4 {
		ea &= 0xFFFFFFFF
	} else if addrSize == 2 {
		ea &= 0xFFFF
	}
	if op.Seg != SegNone {
		if op.Seg == SegFS {
			ea += c.FSBase
		} else if op.Seg == SegGS {
			ea += c.GSBase
		}
		if !c.Is64 {
			ea &= 0xFFFFFFFF
		}
	}
	return ea
}

func (c *CPU) readOp(op *Operand, nextPC uint64, addrSize uint8) (uint64, bool) {
	switch op.Kind {
	case OperReg:
		return c.ReadReg(op.Reg, op.Size), true
	case OperImm:
		return op.Imm, true
	case OperMem:
		ea := c.calcEAWithAddrSize(op, nextPC, addrSize)
		return c.ReadMem(ea, op.Size)
	case OperRel:
		return uint64(int64(nextPC) + op.Disp), true
	default:
		return 0, false
	}
}

func (c *CPU) writeOp(op *Operand, nextPC uint64, addrSize uint8, val uint64) bool {
	switch op.Kind {
	case OperReg:
		c.WriteReg(op.Reg, op.Size, val)
		return true
	case OperMem:
		ea := c.calcEAWithAddrSize(op, nextPC, addrSize)
		return c.WriteMem(ea, op.Size, val)
	default:
		return false
	}
}

func (c *CPU) push(val uint64, size uint8) bool {
	if c.Is64 {
		c.Regs[RSP] -= uint64(size)
		return c.WriteMem(c.Regs[RSP], size, val)
	}
	sp := uint32(c.Regs[RSP]) - uint32(size)
	c.Regs[RSP] = uint64(sp)
	return c.WriteMem(uint64(sp), size, val)
}

func (c *CPU) pop(size uint8) (uint64, bool) {
	if c.Is64 {
		v, ok := c.ReadMem(c.Regs[RSP], size)
		if !ok {
			return 0, false
		}
		c.Regs[RSP] += uint64(size)
		return v, true
	}
	sp := uint32(c.Regs[RSP])
	v, ok := c.ReadMem(uint64(sp), size)
	if !ok {
		return 0, false
	}
	c.Regs[RSP] = uint64(sp + uint32(size))
	return v, true
}

func signBit(sz uint8) uint64 {
	switch sz {
	case 1:
		return 0x80
	case 2:
		return 0x8000
	case 4:
		return 0x80000000
	default:
		return 0x8000000000000000
	}
}

func sextTo64(v uint64, sz uint8) int64 {
	switch sz {
	case 1:
		return int64(int8(v))
	case 2:
		return int64(int16(v))
	case 4:
		return int64(int32(v))
	default:
		return int64(v)
	}
}

const arithFlagMask = FlagCF | FlagPF | FlagAF | FlagZF | FlagSF | FlagOF

func (c *CPU) setZSP(res uint64, sz uint8) uint64 {
	var f uint64
	if res == 0 {
		f |= FlagZF
	}
	if (res & signBit(sz)) != 0 {
		f |= FlagSF
	}
	f |= parityTable[uint8(res)]
	return f
}

func (c *CPU) setLogicFlags(res uint64, sz uint8) {
	res = maskSize(res, sz)
	c.Flags = (c.Flags &^ arithFlagMask) | c.setZSP(res, sz)
}

func (c *CPU) doAdd(a, b, cin uint64, sz uint8) uint64 {
	m := maskSize(^uint64(0), sz)
	a &= m
	b &= m
	var res uint64
	var cf bool
	if sz == 8 {
		sum, c1 := bits.Add64(a, b, cin)
		res = sum
		cf = c1 != 0
	} else {
		raw := a + b + cin
		res = raw & m
		cf = (raw & (m + 1)) != 0
	}
	sb := signBit(sz)
	of := ((^(a ^ b)) & (a ^ res) & sb) != 0
	af := (((a ^ b ^ res) & 0x10) != 0)
	f := c.setZSP(res, sz)
	if cf {
		f |= FlagCF
	}
	if af {
		f |= FlagAF
	}
	if of {
		f |= FlagOF
	}
	c.Flags = (c.Flags &^ arithFlagMask) | f
	return res
}

func (c *CPU) doSub(a, b, cin uint64, sz uint8) uint64 {
	m := maskSize(^uint64(0), sz)
	a &= m
	b &= m
	var res uint64
	var cf bool
	if sz == 8 {
		diff, br := bits.Sub64(a, b, cin)
		res = diff
		cf = br != 0
	} else {
		raw := a - b - cin
		res = raw & m
		cf = (raw & (m + 1)) != 0
	}
	sb := signBit(sz)
	of := (((a ^ b) & (a ^ res)) & sb) != 0
	af := (((a ^ b ^ res) & 0x10) != 0)
	f := c.setZSP(res, sz)
	if cf {
		f |= FlagCF
	}
	if af {
		f |= FlagAF
	}
	if of {
		f |= FlagOF
	}
	c.Flags = (c.Flags &^ arithFlagMask) | f
	return res
}

func (c *CPU) doInc(a uint64, sz uint8) uint64 {
	m := maskSize(^uint64(0), sz)
	a &= m
	res := (a + 1) & m
	sb := signBit(sz)
	of := res == sb
	af := (res & 0xF) == 0
	f := c.setZSP(res, sz)
	if af {
		f |= FlagAF
	}
	if of {
		f |= FlagOF
	}
	// INC preserves CF!
	c.Flags = (c.Flags &^ (FlagPF | FlagAF | FlagZF | FlagSF | FlagOF)) | f
	return res
}

func (c *CPU) doDec(a uint64, sz uint8) uint64 {
	m := maskSize(^uint64(0), sz)
	a &= m
	res := (a - 1) & m
	sb := signBit(sz)
	of := a == sb
	af := (a & 0xF) == 0
	f := c.setZSP(res, sz)
	if af {
		f |= FlagAF
	}
	if of {
		f |= FlagOF
	}
	// DEC preserves CF!
	c.Flags = (c.Flags &^ (FlagPF | FlagAF | FlagZF | FlagSF | FlagOF)) | f
	return res
}

func (c *CPU) doShift(op OpKind, val uint64, rawCnt uint64, sz uint8) uint64 {
	bw := uint(sz) * 8
	cntMask := uint64(31)
	if sz == 8 {
		cntMask = 63
	}
	cnt := uint(rawCnt & cntMask)
	m := maskSize(^uint64(0), sz)
	val &= m
	if cnt == 0 {
		return val
	}
	sb := signBit(sz)

	switch op {
	case OpSHL:
		var res uint64
		var cf bool
		if cnt < bw {
			cf = ((val >> (bw - cnt)) & 1) != 0
			res = (val << cnt) & m
		} else if cnt == bw {
			cf = (val & 1) != 0
			res = 0
		} else {
			cf = false
			res = 0
		}
		f := c.setZSP(res, sz)
		if cf {
			f |= FlagCF
		}
		if cnt == 1 {
			msb := (res & sb) != 0
			if msb != cf {
				f |= FlagOF
			}
		} else {
			// Preserve or clear OF consistently; x86 leaves OF undefined for cnt>1,
			// Intel CPUs compute MSB(res) ^ CF or leave clear.
			msb := (res & sb) != 0
			if msb != cf {
				f |= FlagOF
			}
		}
		c.Flags = (c.Flags &^ arithFlagMask) | f
		return res

	case OpSHR:
		var res uint64
		var cf bool
		if cnt < bw {
			cf = ((val >> (cnt - 1)) & 1) != 0
			res = val >> cnt
		} else if cnt == bw {
			cf = (val & sb) != 0
			res = 0
		} else {
			cf = false
			res = 0
		}
		f := c.setZSP(res, sz)
		if cf {
			f |= FlagCF
		}
		if cnt == 1 && (val&sb) != 0 {
			f |= FlagOF
		}
		c.Flags = (c.Flags &^ arithFlagMask) | f
		return res

	case OpSAR:
		sval := sextTo64(val, sz)
		var res uint64
		var cf bool
		if cnt < bw {
			cf = ((val >> (cnt - 1)) & 1) != 0
			res = uint64(sval>>cnt) & m
		} else {
			if sval < 0 {
				cf = true
				res = m
			} else {
				cf = false
				res = 0
			}
		}
		f := c.setZSP(res, sz)
		if cf {
			f |= FlagCF
		}
		// SAR clears OF for cnt == 1 (and in general sign doesn't change)
		c.Flags = (c.Flags &^ arithFlagMask) | f
		return res

	case OpROL:
		rc := cnt % bw
		res := val
		if rc != 0 {
			res = ((val << rc) | (val >> (bw - rc))) & m
		}
		// ROL only modifies CF and OF (when cnt != 0)
		cf := (res & 1) != 0
		of := ((res & sb) != 0) != cf
		c.Flags &^= (FlagCF | FlagOF)
		if cf {
			c.Flags |= FlagCF
		}
		if of {
			c.Flags |= FlagOF
		}
		return res

	case OpROR:
		rc := cnt % bw
		res := val
		if rc != 0 {
			res = ((val >> rc) | (val << (bw - rc))) & m
		}
		cf := (res & sb) != 0
		of := (((res & sb) != 0) != ((res & (sb >> 1)) != 0))
		c.Flags &^= (FlagCF | FlagOF)
		if cf {
			c.Flags |= FlagCF
		}
		if of {
			c.Flags |= FlagOF
		}
		return res

	case OpRCL:
		rc := cnt % (bw + 1)
		cf := uint64(0)
		if (c.Flags & FlagCF) != 0 {
			cf = 1
		}
		res := val
		for i := uint(0); i < rc; i++ {
			nextCF := (res >> (bw - 1)) & 1
			res = ((res << 1) | cf) & m
			cf = nextCF
		}
		c.Flags &^= (FlagCF | FlagOF)
		if cf != 0 {
			c.Flags |= FlagCF
		}
		if ((res & sb) != 0) != (cf != 0) {
			c.Flags |= FlagOF
		}
		return res

	case OpRCR:
		rc := cnt % (bw + 1)
		cf := uint64(0)
		if (c.Flags & FlagCF) != 0 {
			cf = 1
		}
		res := val
		for i := uint(0); i < rc; i++ {
			nextCF := res & 1
			res = (res >> 1) | (cf << (bw - 1))
			cf = nextCF
		}
		c.Flags &^= (FlagCF | FlagOF)
		if cf != 0 {
			c.Flags |= FlagCF
		}
		if ((res & sb) != 0) != ((res & (sb >> 1)) != 0) {
			c.Flags |= FlagOF
		}
		return res
	}
	return val
}

func (c *CPU) doDoubleShift(isLeft bool, dst, src uint64, rawCnt uint64, sz uint8) uint64 {
	bw := uint(sz) * 8
	cntMask := uint64(31)
	if sz == 8 {
		cntMask = 63
	}
	cnt := uint(rawCnt & cntMask)
	m := maskSize(^uint64(0), sz)
	dst &= m
	src &= m
	if cnt == 0 {
		return dst
	}
	if sz == 2 {
		cnt %= 16
		if cnt == 0 {
			return dst
		}
	}
	sb := signBit(sz)
	var res uint64
	var cf bool
	if isLeft {
		cf = ((dst >> (bw - cnt)) & 1) != 0
		res = ((dst << cnt) | (src >> (bw - cnt))) & m
	} else {
		cf = ((dst >> (cnt - 1)) & 1) != 0
		res = ((dst >> cnt) | (src << (bw - cnt))) & m
	}
	f := c.setZSP(res, sz)
	if cf {
		f |= FlagCF
	}
	if cnt == 1 && (((dst ^ res) & sb) != 0) {
		f |= FlagOF
	}
	c.Flags = (c.Flags &^ arithFlagMask) | f
	return res
}

func (c *CPU) transfer(ins *Inst, target uint64) {
	if !c.Is64 {
		target = uint64(uint32(target))
	}
	if c.OnBranch != nil {
		if c.OnBranch(c, *ins, target) {
			return
		}
	} else if c.onFastBr != nil {
		// Fast skip: if target is inside the VMP section range, it cannot be OEP or an external stub!
		if target < c.fastBrRange[0] || target >= c.fastBrRange[1] {
			if c.onFastBr(target) {
				return
			}
		}
	}
	if c.OnExternal != nil && (target < c.ImgBase || target >= c.ImgBase+uint64(len(c.ImgMem))) {
		if c.OnExternal(c, target) {
			return
		}
	}
	c.RIP = target
}

func (c *CPU) fetchInstPtr(pc uint64, scratch *Inst) *Inst {
	if c.Cache != nil && pc >= c.ImgBase && pc < c.ImgBase+uint64(len(c.ImgMem)) {
		return c.Cache.decodePtrAt(pc)
	}
	var raw []byte
	if len(c.ImgMem) > 0 && pc >= c.ImgBase && pc < c.ImgBase+uint64(len(c.ImgMem)) {
		raw = c.ImgMem[pc-c.ImgBase:]
	} else if len(c.StackMem) > 0 && pc >= c.StackBase && pc < c.StackBase+uint64(len(c.StackMem)) {
		raw = c.StackMem[pc-c.StackBase:]
	} else {
		for i := range c.Extra {
			r := &c.Extra[i]
			if pc >= r.Base && pc < r.Base+uint64(len(r.Data)) {
				raw = r.Data[pc-r.Base:]
				break
			}
		}
	}
	if len(raw) == 0 {
		return nil
	}
	*scratch = Decode(raw, c.Is64)
	if scratch.Op == OpInvalid {
		return nil
	}
	return scratch
}

// Step decodes and executes one x86/x64 instruction at c.RIP.
func (c *CPU) Step() (Inst, error) {
	pc := c.addrMask(c.RIP)
	var scratch Inst
	ins := c.fetchInstPtr(pc, &scratch)
	if ins == nil {
		return Inst{}, fmt.Errorf("x86: failed to decode instruction at 0x%x", pc)
	}
	if c.OnStep != nil {
		if !c.OnStep(c, pc, *ins) {
			return *ins, nil
		}
	}

	nextPC := c.addrMask(pc + uint64(ins.Len))
	c.RIP = nextPC
	c.Steps++

	if err := c.execInst(ins, nextPC); err != nil {
		return *ins, fmt.Errorf("x86: at 0x%x (%s): %w", pc, ins.String(pc), err)
	}
	return *ins, nil
}

// Run executes up to maxSteps instructions, stopping early if OnStep returns false or an error occurs.
func (c *CPU) Run(maxSteps uint64) (uint64, error) {
	var count uint64
	var scratch Inst
	for count < maxSteps {
		pc := c.addrMask(c.RIP)
		ins := c.fetchInstPtr(pc, &scratch)
		if ins == nil {
			return count, fmt.Errorf("x86: failed to decode instruction at 0x%x", pc)
		}
		if c.OnStep != nil {
			if !c.OnStep(c, pc, *ins) {
				return count, nil
			}
		}
		nextPC := c.addrMask(pc + uint64(ins.Len))
		c.RIP = nextPC
		c.Steps++
		count++
		if err := c.execInst(ins, nextPC); err != nil {
			return count, fmt.Errorf("x86: at 0x%x (%s): %w", pc, ins.String(pc), err)
		}
	}
	return count, nil
}

func (c *CPU) execInst(ins *Inst, nextPC uint64) error {
	sz := ins.OpSize
	asz := ins.AddrSize
	if asz == 0 {
		asz = c.ptrSize()
	}

	switch ins.Op {
	case OpNOP, OpPAUSE, OpFENCE, OpPREFETCH, OpWAIT, OpX87NOP, OpLDMXCSR, OpSTMXCSR, OpFXSAVE, OpFXRSTOR:
		return nil

	case OpMOV:
		val, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("read mem failed")
		}
		if !c.writeOp(&ins.Ops[0], nextPC, asz, val) {
			return fmt.Errorf("write mem failed")
		}
		return nil

	case OpMOVZX:
		val, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("read mem failed")
		}
		val = maskSize(val, ins.Ops[1].Size)
		c.WriteReg(ins.Ops[0].Reg, ins.Ops[0].Size, val)
		return nil

	case OpMOVSX, OpMOVSXD:
		val, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("read mem failed")
		}
		sval := uint64(sextTo64(val, ins.Ops[1].Size))
		c.WriteReg(ins.Ops[0].Reg, ins.Ops[0].Size, sval)
		return nil

	case OpLEA:
		var ea uint64
		if ins.Ops[1].Seg == SegNone {
			ea = c.calcEAWithAddrSize(&ins.Ops[1], nextPC, asz)
		} else {
			opNoSeg := ins.Ops[1]
			opNoSeg.Seg = SegNone
			ea = c.calcEAWithAddrSize(&opNoSeg, nextPC, asz)
		}
		c.WriteReg(ins.Ops[0].Reg, ins.Ops[0].Size, ea)
		return nil

	case OpXCHG:
		v0, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("read op0 failed")
		}
		v1, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("read op1 failed")
		}
		if !c.writeOp(&ins.Ops[0], nextPC, asz, v1) || !c.writeOp(&ins.Ops[1], nextPC, asz, v0) {
			return fmt.Errorf("write xchg failed")
		}
		return nil

	case OpXADD:
		v0, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("read op0 failed")
		}
		v1, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("read op1 failed")
		}
		sum := c.doAdd(v0, v1, 0, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, sum) || !c.writeOp(&ins.Ops[1], nextPC, asz, v0) {
			return fmt.Errorf("write xadd failed")
		}
		return nil

	case OpCMPXCHG:
		acc := c.ReadReg(RAX, sz)
		dst, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("read op0 failed")
		}
		c.doSub(acc, dst, 0, sz)
		if acc == dst {
			src, ok := c.readOp(&ins.Ops[1], nextPC, asz)
			if !ok {
				return fmt.Errorf("read op1 failed")
			}
			if !c.writeOp(&ins.Ops[0], nextPC, asz, src) {
				return fmt.Errorf("write cmpxchg failed")
			}
		} else {
			c.WriteReg(RAX, sz, dst)
		}
		return nil

	case OpCMPXCHG8B:
		ea := c.calcEAWithAddrSize(&ins.Ops[0], nextPC, asz)
		if sz == 16 {
			lo, ok1 := c.ReadMem(ea, 8)
			hi, ok2 := c.ReadMem(ea+8, 8)
			if !ok1 || !ok2 {
				return fmt.Errorf("cmpxchg16b read failed")
			}
			if c.Regs[RAX] == lo && c.Regs[RDX] == hi {
				c.Flags |= FlagZF
				c.WriteMem(ea, 8, c.Regs[RBX])
				c.WriteMem(ea+8, 8, c.Regs[RCX])
			} else {
				c.Flags &^= FlagZF
				c.Regs[RAX] = lo
				c.Regs[RDX] = hi
			}
		} else {
			lo, ok1 := c.ReadMem(ea, 4)
			hi, ok2 := c.ReadMem(ea+4, 4)
			if !ok1 || !ok2 {
				return fmt.Errorf("cmpxchg8b read failed")
			}
			if (c.Regs[RAX]&0xFFFFFFFF) == lo && (c.Regs[RDX]&0xFFFFFFFF) == hi {
				c.Flags |= FlagZF
				c.WriteMem(ea, 4, c.Regs[RBX])
				c.WriteMem(ea+4, 4, c.Regs[RCX])
			} else {
				c.Flags &^= FlagZF
				c.WriteReg(RAX, 4, lo)
				c.WriteReg(RDX, 4, hi)
			}
		}
		return nil

	// ALU
	case OpADD:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("alu read failed")
		}
		res := c.doAdd(a, b, 0, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("alu write failed")
		}
		return nil

	case OpADC:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("alu read failed")
		}
		cin := uint64(0)
		if (c.Flags & FlagCF) != 0 {
			cin = 1
		}
		res := c.doAdd(a, b, cin, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("alu write failed")
		}
		return nil

	case OpSUB:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("alu read failed")
		}
		res := c.doSub(a, b, 0, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("alu write failed")
		}
		return nil

	case OpSBB:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("alu read failed")
		}
		cin := uint64(0)
		if (c.Flags & FlagCF) != 0 {
			cin = 1
		}
		res := c.doSub(a, b, cin, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("alu write failed")
		}
		return nil

	case OpCMP:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("cmp read failed")
		}
		c.doSub(a, b, 0, sz)
		return nil

	case OpAND:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("and read failed")
		}
		res := maskSize(a&b, sz)
		c.setLogicFlags(res, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("and write failed")
		}
		return nil

	case OpOR:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("or read failed")
		}
		res := maskSize(a|b, sz)
		c.setLogicFlags(res, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("or write failed")
		}
		return nil

	case OpXOR:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("xor read failed")
		}
		res := maskSize(a^b, sz)
		c.setLogicFlags(res, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("xor write failed")
		}
		return nil

	case OpTEST:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		b, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("test read failed")
		}
		c.setLogicFlags(a&b, sz)
		return nil

	case OpNOT:
		a, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("not read failed")
		}
		// NOT does NOT modify flags!
		if !c.writeOp(&ins.Ops[0], nextPC, asz, maskSize(^a, sz)) {
			return fmt.Errorf("not write failed")
		}
		return nil

	case OpNEG:
		a, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("neg read failed")
		}
		res := c.doSub(0, a, 0, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("neg write failed")
		}
		return nil

	case OpINC:
		a, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("inc read failed")
		}
		res := c.doInc(a, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("inc write failed")
		}
		return nil

	case OpDEC:
		a, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("dec read failed")
		}
		res := c.doDec(a, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("dec write failed")
		}
		return nil

	// Shifts and rotates
	case OpSHL, OpSHR, OpSAR, OpROL, OpROR, OpRCL, OpRCR:
		a, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		cnt, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok1 || !ok2 {
			return fmt.Errorf("shift read failed")
		}
		res := c.doShift(ins.Op, a, cnt, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("shift write failed")
		}
		return nil

	case OpSHLD, OpSHRD:
		dst, ok1 := c.readOp(&ins.Ops[0], nextPC, asz)
		src, ok2 := c.readOp(&ins.Ops[1], nextPC, asz)
		cnt, ok3 := c.readOp(&ins.Ops[2], nextPC, asz)
		if !ok1 || !ok2 || !ok3 {
			return fmt.Errorf("double shift read failed")
		}
		res := c.doDoubleShift(ins.Op == OpSHLD, dst, src, cnt, sz)
		if !c.writeOp(&ins.Ops[0], nextPC, asz, res) {
			return fmt.Errorf("double shift write failed")
		}
		return nil

	// Multiply / Divide
	case OpMUL:
		src, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("mul read failed")
		}
		var of bool
		switch sz {
		case 1:
			p := uint16(c.ReadReg(RAX, 1)) * uint16(src&0xFF)
			c.WriteReg(RAX, 2, uint64(p))
			of = (p >> 8) != 0
		case 2:
			p := uint32(c.ReadReg(RAX, 2)) * uint32(src&0xFFFF)
			c.WriteReg(RAX, 2, uint64(p&0xFFFF))
			c.WriteReg(RDX, 2, uint64(p>>16))
			of = (p >> 16) != 0
		case 4:
			p := uint64(uint32(c.ReadReg(RAX, 4))) * uint64(uint32(src))
			c.WriteReg(RAX, 4, p&0xFFFFFFFF)
			c.WriteReg(RDX, 4, p>>32)
			of = (p >> 32) != 0
		case 8:
			hi, lo := bits.Mul64(c.Regs[RAX], src)
			c.Regs[RAX] = lo
			c.Regs[RDX] = hi
			of = hi != 0
		}
		c.Flags &^= (FlagCF | FlagOF)
		if of {
			c.Flags |= FlagCF | FlagOF
		}
		return nil

	case OpIMUL:
		switch ins.NumOps {
		case 1:
			src, ok := c.readOp(&ins.Ops[0], nextPC, asz)
			if !ok {
				return fmt.Errorf("imul read failed")
			}
			var of bool
			switch sz {
			case 1:
				p := int16(int8(c.ReadReg(RAX, 1))) * int16(int8(src))
				c.WriteReg(RAX, 2, uint64(uint16(p)))
				of = int16(int8(p)) != p
			case 2:
				p := int32(int16(c.ReadReg(RAX, 2))) * int32(int16(src))
				c.WriteReg(RAX, 2, uint64(uint16(p)))
				c.WriteReg(RDX, 2, uint64(uint16(p>>16)))
				of = int32(int16(p)) != p
			case 4:
				p := int64(int32(c.ReadReg(RAX, 4))) * int64(int32(src))
				c.WriteReg(RAX, 4, uint64(uint32(p)))
				c.WriteReg(RDX, 4, uint64(uint32(p>>32)))
				of = int64(int32(p)) != p
			case 8:
				a := int64(c.Regs[RAX])
				b := int64(src)
				neg := (a < 0) != (b < 0)
				ua, ub := uint64(a), uint64(b)
				if a < 0 {
					ua = -ua
				}
				if b < 0 {
					ub = -ub
				}
				hi, lo := bits.Mul64(ua, ub)
				if neg {
					lo = ^lo + 1
					hi = ^hi
					if lo == 0 {
						hi++
					}
				}
				c.Regs[RAX] = lo
				c.Regs[RDX] = hi
				signExt := uint64(0)
				if int64(lo) < 0 {
					signExt = ^uint64(0)
				}
				of = hi != signExt
			}
			c.Flags &^= (FlagCF | FlagOF)
			if of {
				c.Flags |= FlagCF | FlagOF
			}
		case 2, 3:
			var a, b uint64
			var ok1, ok2 bool
			if ins.NumOps == 2 {
				a, ok1 = c.readOp(&ins.Ops[0], nextPC, asz)
				b, ok2 = c.readOp(&ins.Ops[1], nextPC, asz)
			} else {
				a, ok1 = c.readOp(&ins.Ops[1], nextPC, asz)
				b, ok2 = c.readOp(&ins.Ops[2], nextPC, asz)
			}
			if !ok1 || !ok2 {
				return fmt.Errorf("imul read failed")
			}
			sa := sextTo64(a, sz)
			sb := sextTo64(b, sz)
			var res uint64
			var of bool
			if sz == 8 {
				neg := (sa < 0) != (sb < 0)
				ua, ub := uint64(sa), uint64(sb)
				if sa < 0 {
					ua = -ua
				}
				if sb < 0 {
					ub = -ub
				}
				hi, lo := bits.Mul64(ua, ub)
				if neg {
					lo = ^lo + 1
					hi = ^hi
					if lo == 0 {
						hi++
					}
				}
				res = lo
				signExt := uint64(0)
				if int64(lo) < 0 {
					signExt = ^uint64(0)
				}
				of = hi != signExt
			} else {
				p := sa * sb
				res = maskSize(uint64(p), sz)
				of = sextTo64(res, sz) != p
			}
			c.WriteReg(ins.Ops[0].Reg, sz, res)
			c.Flags &^= (FlagCF | FlagOF)
			if of {
				c.Flags |= FlagCF | FlagOF
			}
		}
		return nil

	case OpDIV:
		d, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("div read failed")
		}
		d = maskSize(d, sz)
		if d == 0 {
			return fmt.Errorf("divide by zero")
		}
		switch sz {
		case 1:
			num := uint16(c.ReadReg(RAX, 2))
			q := num / uint16(d)
			r := num % uint16(d)
			c.WriteReg(RAX, 1, uint64(q))
			c.WriteReg(AH, 1, uint64(r))
		case 2:
			num := (uint32(c.ReadReg(RDX, 2)) << 16) | uint32(c.ReadReg(RAX, 2))
			c.WriteReg(RAX, 2, uint64(num/uint32(d)))
			c.WriteReg(RDX, 2, uint64(num%uint32(d)))
		case 4:
			num := (uint64(uint32(c.ReadReg(RDX, 4))) << 32) | uint64(uint32(c.ReadReg(RAX, 4)))
			c.WriteReg(RAX, 4, num/d)
			c.WriteReg(RDX, 4, num%d)
		case 8:
			if c.Regs[RDX] >= d {
				return fmt.Errorf("div overflow")
			}
			q, r := bits.Div64(c.Regs[RDX], c.Regs[RAX], d)
			c.Regs[RAX] = q
			c.Regs[RDX] = r
		}
		return nil

	case OpIDIV:
		d, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("idiv read failed")
		}
		sd := sextTo64(d, sz)
		if sd == 0 {
			return fmt.Errorf("idiv by zero")
		}
		switch sz {
		case 1:
			num := int16(c.ReadReg(RAX, 2))
			if int16(sd) == -1 && num == -32768 {
				return fmt.Errorf("idiv overflow")
			}
			q := num / int16(sd)
			r := num % int16(sd)
			c.WriteReg(RAX, 1, uint64(uint8(q)))
			c.WriteReg(AH, 1, uint64(uint8(r)))
		case 2:
			num := int32((uint32(c.ReadReg(RDX, 2)) << 16) | uint32(c.ReadReg(RAX, 2)))
			if int32(sd) == -1 && num == -2147483648 {
				return fmt.Errorf("idiv overflow")
			}
			c.WriteReg(RAX, 2, uint64(uint16(num/int32(sd))))
			c.WriteReg(RDX, 2, uint64(uint16(num%int32(sd))))
		case 4:
			num := int64((uint64(uint32(c.ReadReg(RDX, 4))) << 32) | uint64(uint32(c.ReadReg(RAX, 4))))
			if sd == -1 && num == -9223372036854775808 {
				return fmt.Errorf("idiv overflow")
			}
			c.WriteReg(RAX, 4, uint64(uint32(num/sd)))
			c.WriteReg(RDX, 4, uint64(uint32(num%sd)))
		case 8:
			hi, lo := c.Regs[RDX], c.Regs[RAX]
			numNeg := int64(hi) < 0
			if numNeg {
				lo = ^lo + 1
				hi = ^hi
				if lo == 0 {
					hi++
				}
			}
			denNeg := sd < 0
			ud := uint64(sd)
			if denNeg {
				ud = -ud
			}
			if hi >= ud {
				return fmt.Errorf("idiv overflow")
			}
			uq, ur := bits.Div64(hi, lo, ud)
			if numNeg != denNeg {
				uq = -uq
			}
			if numNeg {
				ur = -ur
			}
			c.Regs[RAX] = uq
			c.Regs[RDX] = ur
		}
		return nil

	// Sign-extension ops
	case OpCBW:
		c.WriteReg(RAX, 2, uint64(int16(int8(c.ReadReg(RAX, 1)))))
		return nil
	case OpCWDE:
		c.WriteReg(RAX, 4, uint64(int32(int16(c.ReadReg(RAX, 2)))))
		return nil
	case OpCDQE:
		c.Regs[RAX] = uint64(int64(int32(c.ReadReg(RAX, 4))))
		return nil
	case OpCWD:
		if (c.ReadReg(RAX, 2) & 0x8000) != 0 {
			c.WriteReg(RDX, 2, 0xFFFF)
		} else {
			c.WriteReg(RDX, 2, 0)
		}
		return nil
	case OpCDQ:
		if (c.ReadReg(RAX, 4) & 0x80000000) != 0 {
			c.WriteReg(RDX, 4, 0xFFFFFFFF)
		} else {
			c.WriteReg(RDX, 4, 0)
		}
		return nil
	case OpCQO:
		if int64(c.Regs[RAX]) < 0 {
			c.Regs[RDX] = ^uint64(0)
		} else {
			c.Regs[RDX] = 0
		}
		return nil

	// Bit operations
	case OpBT, OpBTS, OpBTR, OpBTC:
		bitIdxRaw, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("bt bit index read failed")
		}
		bw := uint64(sz) * 8
		if ins.Ops[0].Kind == OperReg {
			bidx := bitIdxRaw & (bw - 1)
			v := c.ReadReg(ins.Ops[0].Reg, sz)
			bit := (v >> bidx) & 1
			c.Flags &^= FlagCF
			if bit != 0 {
				c.Flags |= FlagCF
			}
			switch ins.Op {
			case OpBTS:
				c.WriteReg(ins.Ops[0].Reg, sz, v|(uint64(1)<<bidx))
			case OpBTR:
				c.WriteReg(ins.Ops[0].Reg, sz, v&^(uint64(1)<<bidx))
			case OpBTC:
				c.WriteReg(ins.Ops[0].Reg, sz, v^(uint64(1)<<bidx))
			}
		} else {
			// Memory operand: register bit offset is signed and can step across bytes!
			ea := c.calcEAWithAddrSize(&ins.Ops[0], nextPC, asz)
			var signedIdx int64
			if ins.Ops[1].Kind == OperImm {
				signedIdx = int64(bitIdxRaw & (bw - 1))
			} else {
				signedIdx = sextTo64(bitIdxRaw, sz)
			}
			byteOff := signedIdx >> 3
			bitInByte := uint(signedIdx & 7)
			byteAddr := uint64(int64(ea) + byteOff)
			bv, ok := c.ReadMem(byteAddr, 1)
			if !ok {
				return fmt.Errorf("bt mem read failed")
			}
			c.Flags &^= FlagCF
			if ((bv >> bitInByte) & 1) != 0 {
				c.Flags |= FlagCF
			}
			switch ins.Op {
			case OpBTS:
				c.WriteMem(byteAddr, 1, bv|(1<<bitInByte))
			case OpBTR:
				c.WriteMem(byteAddr, 1, bv&^(1<<bitInByte))
			case OpBTC:
				c.WriteMem(byteAddr, 1, bv^(1<<bitInByte))
			}
		}
		return nil

	case OpBSF:
		src, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("bsf read failed")
		}
		src = maskSize(src, sz)
		if src == 0 {
			c.Flags |= FlagZF
		} else {
			c.Flags &^= FlagZF
			c.WriteReg(ins.Ops[0].Reg, sz, uint64(bits.TrailingZeros64(src)))
		}
		return nil

	case OpBSR:
		src, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("bsr read failed")
		}
		src = maskSize(src, sz)
		if src == 0 {
			c.Flags |= FlagZF
		} else {
			c.Flags &^= FlagZF
			c.WriteReg(ins.Ops[0].Reg, sz, uint64(63-bits.LeadingZeros64(src)))
		}
		return nil

	case OpTZCNT:
		src, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("tzcnt read failed")
		}
		src = maskSize(src, sz)
		c.Flags &^= (FlagCF | FlagZF)
		if src == 0 {
			c.Flags |= FlagCF
			c.WriteReg(ins.Ops[0].Reg, sz, uint64(sz)*8)
		} else {
			tz := uint64(bits.TrailingZeros64(src))
			if tz == 0 {
				c.Flags |= FlagZF
			}
			c.WriteReg(ins.Ops[0].Reg, sz, tz)
		}
		return nil

	case OpLZCNT:
		src, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("lzcnt read failed")
		}
		src = maskSize(src, sz)
		c.Flags &^= (FlagCF | FlagZF)
		bw := int(sz) * 8
		if src == 0 {
			c.Flags |= FlagCF
			c.WriteReg(ins.Ops[0].Reg, sz, uint64(bw))
		} else {
			lz := uint64(bits.LeadingZeros64(src) - (64 - bw))
			if lz == 0 {
				c.Flags |= FlagZF
			}
			c.WriteReg(ins.Ops[0].Reg, sz, lz)
		}
		return nil

	case OpPOPCNT:
		src, ok := c.readOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("popcnt read failed")
		}
		cnt := uint64(bits.OnesCount64(maskSize(src, sz)))
		c.Flags &^= arithFlagMask
		if cnt == 0 {
			c.Flags |= FlagZF
		}
		c.WriteReg(ins.Ops[0].Reg, sz, cnt)
		return nil

	case OpBSWAP:
		v := c.ReadReg(ins.Ops[0].Reg, sz)
		switch sz {
		case 2:
			// Intel SDM: BSWAP r16 leaves undefined/zeros on modern x86; preserve zeroing
			c.WriteReg(ins.Ops[0].Reg, 2, 0)
		case 4:
			c.WriteReg(ins.Ops[0].Reg, 4, uint64(bits.ReverseBytes32(uint32(v))))
		case 8:
			c.WriteReg(ins.Ops[0].Reg, 8, bits.ReverseBytes64(v))
		}
		return nil

	// Stack
	case OpPUSH:
		val, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("push read failed")
		}
		if !c.push(val, sz) {
			return fmt.Errorf("push stack write failed")
		}
		return nil

	case OpPOP:
		val, ok := c.pop(sz)
		if !ok {
			return fmt.Errorf("pop stack read failed")
		}
		// Note: POP [rsp+off] computes EA using post-incremented RSP (already incremented by c.pop)!
		if !c.writeOp(&ins.Ops[0], nextPC, asz, val) {
			return fmt.Errorf("pop write failed")
		}
		return nil

	case OpPUSHF:
		f := (c.Flags & 0x3F7FD5) | 0x202
		if !c.push(f, sz) {
			return fmt.Errorf("pushf stack write failed")
		}
		return nil

	case OpPOPF:
		f, ok := c.pop(sz)
		if !ok {
			return fmt.Errorf("popf stack read failed")
		}
		if sz == 2 {
			c.Flags = (c.Flags &^ 0xFFFF) | (f & 0xFFFF) | 0x2
		} else {
			c.Flags = (f & 0x3F7FD5) | 0x202
		}
		return nil

	case OpPUSHAD:
		origESP := uint32(c.Regs[RSP])
		for _, r := range [8]uint8{RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI} {
			v := c.Regs[r]
			if r == RSP {
				v = uint64(origESP)
			}
			if !c.push(v, 4) {
				return fmt.Errorf("pushad failed")
			}
		}
		return nil

	case OpPOPAD:
		for _, r := range [8]uint8{RDI, RSI, RBP, RSP, RBX, RDX, RCX, RAX} {
			v, ok := c.pop(4)
			if !ok {
				return fmt.Errorf("popad failed")
			}
			if r != RSP {
				c.WriteReg(r, 4, v)
			}
		}
		return nil

	case OpLEAVE:
		psz := c.ptrSize()
		c.WriteReg(RSP, psz, c.ReadReg(RBP, psz))
		v, ok := c.pop(psz)
		if !ok {
			return fmt.Errorf("leave pop failed")
		}
		c.WriteReg(RBP, psz, v)
		return nil

	case OpENTER:
		psz := c.ptrSize()
		if !c.push(c.ReadReg(RBP, psz), psz) {
			return fmt.Errorf("enter push failed")
		}
		frame := c.ReadReg(RSP, psz)
		c.WriteReg(RBP, psz, frame)
		c.WriteReg(RSP, psz, frame-ins.Ops[0].Imm)
		return nil

	case OpPUSHSEG:
		if !c.push(0, sz) {
			return fmt.Errorf("pushseg failed")
		}
		return nil

	case OpPOPSEG:
		if _, ok := c.pop(sz); !ok {
			return fmt.Errorf("popseg failed")
		}
		return nil

	case OpMOVSEG:
		if ins.Ops[0].Kind != OperImm {
			c.writeOp(&ins.Ops[0], nextPC, asz, 0)
		}
		return nil

	// Control flow
	case OpJMP:
		target, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("jmp target read failed")
		}
		c.transfer(ins, target)
		return nil

	case OpJCC:
		if c.EvalCC(ins.CC) {
			target := uint64(int64(nextPC) + ins.Ops[0].Disp)
			c.transfer(ins, target)
		}
		return nil

	case OpCALL:
		target, ok := c.readOp(&ins.Ops[0], nextPC, asz)
		if !ok {
			return fmt.Errorf("call target read failed")
		}
		if !c.push(nextPC, c.ptrSize()) {
			return fmt.Errorf("call push ret failed")
		}
		c.transfer(ins, target)
		return nil

	case OpRET:
		target, ok := c.pop(c.ptrSize())
		if !ok {
			return fmt.Errorf("ret pop failed")
		}
		if ins.NumOps == 1 {
			if c.Is64 {
				c.Regs[RSP] += ins.Ops[0].Imm
			} else {
				c.Regs[RSP] = uint64(uint32(c.Regs[RSP]) + uint32(ins.Ops[0].Imm))
			}
		}
		c.transfer(ins, target)
		return nil

	case OpRETF:
		target, ok := c.pop(c.ptrSize())
		if !ok {
			return fmt.Errorf("retf pop failed")
		}
		_, _ = c.pop(c.ptrSize()) // discard CS
		if ins.NumOps == 1 {
			if c.Is64 {
				c.Regs[RSP] += ins.Ops[0].Imm
			} else {
				c.Regs[RSP] = uint64(uint32(c.Regs[RSP]) + uint32(ins.Ops[0].Imm))
			}
		}
		c.transfer(ins, target)
		return nil

	case OpLOOP, OpLOOPE, OpLOOPNE:
		cnt := c.ReadReg(RCX, asz) - 1
		c.WriteReg(RCX, asz, cnt)
		take := maskSize(cnt, asz) != 0
		if ins.Op == OpLOOPE {
			take = take && (c.Flags&FlagZF) != 0
		} else if ins.Op == OpLOOPNE {
			take = take && (c.Flags&FlagZF) == 0
		}
		if take {
			target := uint64(int64(nextPC) + ins.Ops[0].Disp)
			c.transfer(ins, target)
		}
		return nil

	case OpJRCXZ:
		if c.ReadReg(RCX, asz) == 0 {
			target := uint64(int64(nextPC) + ins.Ops[0].Disp)
			c.transfer(ins, target)
		}
		return nil

	// CMOVcc / SETcc
	case OpCMOVCC:
		if c.EvalCC(ins.CC) {
			val, ok := c.readOp(&ins.Ops[1], nextPC, asz)
			if !ok {
				return fmt.Errorf("cmov read failed")
			}
			c.WriteReg(ins.Ops[0].Reg, sz, val)
		} else if sz == 4 && c.Is64 {
			// On x86-64, 32-bit CMOVcc STILL zeroes upper 32 bits even when condition is false!
			c.Regs[ins.Ops[0].Reg&15] &= 0xFFFFFFFF
		}
		return nil

	case OpSETCC:
		v := uint64(0)
		if c.EvalCC(ins.CC) {
			v = 1
		}
		if !c.writeOp(&ins.Ops[0], nextPC, asz, v) {
			return fmt.Errorf("setcc write failed")
		}
		return nil

	// Flag instructions
	case OpCLC:
		c.Flags &^= FlagCF
		return nil
	case OpSTC:
		c.Flags |= FlagCF
		return nil
	case OpCMC:
		c.Flags ^= FlagCF
		return nil
	case OpCLD:
		c.Flags &^= FlagDF
		return nil
	case OpSTD:
		c.Flags |= FlagDF
		return nil
	case OpLAHF:
		ah := (c.Flags & (FlagCF | FlagPF | FlagAF | FlagZF | FlagSF)) | 0x02
		c.WriteReg(AH, 1, ah)
		return nil
	case OpSAHF:
		ah := c.ReadReg(AH, 1)
		c.Flags = (c.Flags &^ (FlagCF | FlagPF | FlagAF | FlagZF | FlagSF)) | (ah & (FlagCF | FlagPF | FlagAF | FlagZF | FlagSF))
		return nil
	case OpSALC:
		if (c.Flags & FlagCF) != 0 {
			c.WriteReg(RAX, 1, 0xFF)
		} else {
			c.WriteReg(RAX, 1, 0)
		}
		return nil

	// String operations (with fast bulk path for REP MOVS / REP STOS)
	case OpMOVS, OpSTOS, OpLODS, OpSCAS, OpCMPS:
		return c.execStringOp(ins, sz, asz)

	// System / anti-debug / anti-VM instructions
	case OpCPUID:
		c.execCPUID()
		return nil

	case OpRDTSC:
		c.tscCounter += 100
		c.WriteReg(RAX, 4, c.tscCounter&0xFFFFFFFF)
		c.WriteReg(RDX, 4, c.tscCounter>>32)
		return nil

	case OpRDTSCP:
		c.tscCounter += 100
		c.WriteReg(RAX, 4, c.tscCounter&0xFFFFFFFF)
		c.WriteReg(RDX, 4, c.tscCounter>>32)
		c.WriteReg(RCX, 4, 0)
		return nil

	case OpXGETBV:
		// Report standard x87 + SSE + AVX enabled (XCR0 = 7)
		c.WriteReg(RAX, 4, 7)
		c.WriteReg(RDX, 4, 0)
		return nil

	case OpSYSCALL, OpSYSENTER, OpINT:
		if c.OnSyscall != nil && c.OnSyscall(c, *ins) {
			return nil
		}
		return fmt.Errorf("unhandled system instruction %s", ins.Op)

	case OpINT3, OpUD2:
		return fmt.Errorf("trap instruction %s", ins.Op)

	case OpXLAT:
		al := c.ReadReg(RAX, 1)
		base := c.ReadReg(RBX, asz)
		addr := base + al
		if ins.Ops[0].Seg == SegFS {
			addr += c.FSBase
		} else if ins.Ops[0].Seg == SegGS {
			addr += c.GSBase
		}
		v, ok := c.ReadMem(addr, 1)
		if !ok {
			return fmt.Errorf("xlat read failed")
		}
		c.WriteReg(RAX, 1, v)
		return nil

	// Legacy BCD (rarely emitted as junk in x86 VMP mutation)
	case OpDAA, OpDAS, OpAAA, OpAAS, OpAAM, OpAAD, OpBOUND, OpARPL, OpINTO:
		return nil

	// Basic SSE moves & operations
	case OpMOVDQU, OpMOVDQA, OpMOVUPS, OpMOVAPS, OpMOVSD, OpMOVSS, OpMOVD, OpMOVQ,
		OpPXOR, OpPOR, OpPAND, OpPANDN, OpPCMPEQB, OpPCMPEQD, OpPMOVMSKB,
		OpPSHUFD, OpPUNPCKLBW, OpPUNPCKLWD, OpPSLLQ, OpPSRLQ, OpPSLLDQ, OpPSRLDQ:
		return c.execSSE(ins, nextPC, asz)
	}

	return fmt.Errorf("unsupported op %s", ins.Op)
}

func (c *CPU) execStringOp(ins *Inst, sz uint8, asz uint8) error {
	step := int64(sz)
	if (c.Flags & FlagDF) != 0 {
		step = -step
	}

	// Single-iteration helper when no REP prefix
	if ins.Rep == RepNone {
		switch ins.Op {
		case OpMOVS:
			si := c.ReadReg(RSI, asz)
			di := c.ReadReg(RDI, asz)
			v, ok := c.ReadMem(si, sz)
			if !ok {
				return fmt.Errorf("movs read failed at 0x%x", si)
			}
			if !c.WriteMem(di, sz, v) {
				return fmt.Errorf("movs write failed at 0x%x", di)
			}
			c.WriteReg(RSI, asz, uint64(int64(si)+step))
			c.WriteReg(RDI, asz, uint64(int64(di)+step))
		case OpSTOS:
			di := c.ReadReg(RDI, asz)
			v := c.ReadReg(RAX, sz)
			if !c.WriteMem(di, sz, v) {
				return fmt.Errorf("stos write failed at 0x%x", di)
			}
			c.WriteReg(RDI, asz, uint64(int64(di)+step))
		case OpLODS:
			si := c.ReadReg(RSI, asz)
			v, ok := c.ReadMem(si, sz)
			if !ok {
				return fmt.Errorf("lods read failed at 0x%x", si)
			}
			c.WriteReg(RAX, sz, v)
			c.WriteReg(RSI, asz, uint64(int64(si)+step))
		case OpSCAS:
			di := c.ReadReg(RDI, asz)
			v, ok := c.ReadMem(di, sz)
			if !ok {
				return fmt.Errorf("scas read failed at 0x%x", di)
			}
			c.doSub(c.ReadReg(RAX, sz), v, 0, sz)
			c.WriteReg(RDI, asz, uint64(int64(di)+step))
		case OpCMPS:
			si := c.ReadReg(RSI, asz)
			di := c.ReadReg(RDI, asz)
			v1, ok1 := c.ReadMem(si, sz)
			v2, ok2 := c.ReadMem(di, sz)
			if !ok1 || !ok2 {
				return fmt.Errorf("cmps read failed")
			}
			c.doSub(v1, v2, 0, sz)
			c.WriteReg(RSI, asz, uint64(int64(si)+step))
			c.WriteReg(RDI, asz, uint64(int64(di)+step))
		}
		return nil
	}

	// REP / REPE / REPNE prefixed loop
	cnt := c.ReadReg(RCX, asz)
	if cnt == 0 {
		return nil
	}

	// Fast bulk path for forward REP MOVS when no hooks are installed
	if ins.Op == OpMOVS && step > 0 && c.OnMemRead == nil && c.OnMemWrite == nil && cnt <= 0x10000000 {
		totalBytes := int(cnt * uint64(sz))
		si := c.ReadReg(RSI, asz)
		di := c.ReadReg(RDI, asz)
		src, _, _ := c.resolveSlice(c.addrMask(si), totalBytes)
		dst, ro, isImg := c.resolveSlice(c.addrMask(di), totalBytes)
		if src != nil && dst != nil {
			if !ro {
				copy(dst, src)
				if isImg && c.Cache != nil {
					c.Cache.InvalidateRange(c.addrMask(di), uint64(totalBytes))
				}
			}
			c.WriteReg(RSI, asz, si+uint64(totalBytes))
			c.WriteReg(RDI, asz, di+uint64(totalBytes))
			c.WriteReg(RCX, asz, 0)
			return nil
		}
	}

	// Fast bulk path for forward REP STOSB when no write hook is installed
	if ins.Op == OpSTOS && sz == 1 && step > 0 && c.OnMemWrite == nil && cnt <= 0x10000000 {
		di := c.ReadReg(RDI, asz)
		dst, ro, isImg := c.resolveSlice(c.addrMask(di), int(cnt))
		if dst != nil {
			if !ro {
				b := byte(c.Regs[RAX])
				if b == 0 {
					clear(dst)
				} else {
					for i := range dst {
						dst[i] = b
					}
				}
				if isImg && c.Cache != nil {
					c.Cache.InvalidateRange(c.addrMask(di), cnt)
				}
			}
			c.WriteReg(RDI, asz, di+cnt)
			c.WriteReg(RCX, asz, 0)
			return nil
		}
	}

	// General REP loop
	si := c.ReadReg(RSI, asz)
	di := c.ReadReg(RDI, asz)
	for cnt > 0 {
		switch ins.Op {
		case OpMOVS:
			v, ok := c.ReadMem(si, sz)
			if !ok {
				return fmt.Errorf("rep movs read failed at 0x%x", si)
			}
			if !c.WriteMem(di, sz, v) {
				return fmt.Errorf("rep movs write failed at 0x%x", di)
			}
			si = maskSize(uint64(int64(si)+step), asz)
			di = maskSize(uint64(int64(di)+step), asz)
			cnt--
		case OpSTOS:
			if !c.WriteMem(di, sz, c.ReadReg(RAX, sz)) {
				return fmt.Errorf("rep stos write failed at 0x%x", di)
			}
			di = maskSize(uint64(int64(di)+step), asz)
			cnt--
		case OpLODS:
			v, ok := c.ReadMem(si, sz)
			if !ok {
				return fmt.Errorf("rep lods read failed at 0x%x", si)
			}
			c.WriteReg(RAX, sz, v)
			si = maskSize(uint64(int64(si)+step), asz)
			cnt--
		case OpSCAS:
			v, ok := c.ReadMem(di, sz)
			if !ok {
				return fmt.Errorf("rep scas read failed at 0x%x", di)
			}
			c.doSub(c.ReadReg(RAX, sz), v, 0, sz)
			di = maskSize(uint64(int64(di)+step), asz)
			cnt--
			zf := (c.Flags & FlagZF) != 0
			if (ins.Rep == RepE && !zf) || (ins.Rep == RepNE && zf) {
				goto doneRep
			}
		case OpCMPS:
			v1, ok1 := c.ReadMem(si, sz)
			v2, ok2 := c.ReadMem(di, sz)
			if !ok1 || !ok2 {
				return fmt.Errorf("rep cmps read failed")
			}
			c.doSub(v1, v2, 0, sz)
			si = maskSize(uint64(int64(si)+step), asz)
			di = maskSize(uint64(int64(di)+step), asz)
			cnt--
			zf := (c.Flags & FlagZF) != 0
			if (ins.Rep == RepE && !zf) || (ins.Rep == RepNE && zf) {
				goto doneRep
			}
		}
	}
doneRep:
	c.WriteReg(RCX, asz, cnt)
	if ins.Op == OpMOVS || ins.Op == OpLODS || ins.Op == OpCMPS {
		c.WriteReg(RSI, asz, si)
	}
	if ins.Op == OpMOVS || ins.Op == OpSTOS || ins.Op == OpSCAS || ins.Op == OpCMPS {
		c.WriteReg(RDI, asz, di)
	}
	return nil
}

// execCPUID returns clean bare-metal Intel CPUID signatures (hypervisor bit 31 = 0!)
// so VMP CheckVirtualMachine checks pass cleanly.
func (c *CPU) execCPUID() {
	leaf := uint32(c.Regs[RAX])
	switch leaf {
	case 0:
		// GenuineIntel, max basic leaf 0x0D
		c.WriteReg(RAX, 4, 0x0D)
		c.WriteReg(RBX, 4, 0x756E6547) // "Genu"
		c.WriteReg(RDX, 4, 0x49656E69) // "ineI"
		c.WriteReg(RCX, 4, 0x6C65746E) // "ntel"
	case 1:
		// Bare-metal Intel Core i7 features; ECX bit 31 (hypervisor present) = 0!
		c.WriteReg(RAX, 4, 0x000906EA)
		c.WriteReg(RBX, 4, 0x00100800)
		c.WriteReg(RCX, 4, 0x7FFAFBBF) // SSE3..AVX/AES/POPCNT/RDRAND, bit 31 = 0!
		c.WriteReg(RDX, 4, 0xBFEBFBFF) // FPU/TSC/CMOV/MMX/SSE/SSE2
	case 0x80000000:
		c.WriteReg(RAX, 4, 0x80000008)
		c.WriteReg(RBX, 4, 0)
		c.WriteReg(RCX, 4, 0)
		c.WriteReg(RDX, 4, 0)
	case 0x80000002: // "Intel(R) Core(TM"
		c.WriteReg(RAX, 4, 0x65746E49)
		c.WriteReg(RBX, 4, 0x2952286C)
		c.WriteReg(RCX, 4, 0x726F4320)
		c.WriteReg(RDX, 4, 0x4D542865)
	case 0x80000003: // ") i7-8700K CPU @"
		c.WriteReg(RAX, 4, 0x37692029)
		c.WriteReg(RBX, 4, 0x37382D20)
		c.WriteReg(RCX, 4, 0x204B3030)
		c.WriteReg(RDX, 4, 0x20555043)
	case 0x80000004: // " 3.70GHz"
		c.WriteReg(RAX, 4, 0x2E332040)
		c.WriteReg(RBX, 4, 0x48473037)
		c.WriteReg(RCX, 4, 0x0000007A)
		c.WriteReg(RDX, 4, 0)
	default:
		// Hypervisor leaves 0x40000000+ return all zeroes (no hypervisor!)
		c.WriteReg(RAX, 4, 0)
		c.WriteReg(RBX, 4, 0)
		c.WriteReg(RCX, 4, 0)
		c.WriteReg(RDX, 4, 0)
	}
}

func (c *CPU) readXMMOp(op *Operand, nextPC uint64, asz uint8) ([2]uint64, bool) {
	if op.Kind == OperReg {
		if op.Reg >= XMM0 && op.Reg <= XMM15 {
			return c.XMM[op.Reg-XMM0], true
		}
		return [2]uint64{c.ReadReg(op.Reg, op.Size), 0}, true
	}
	ea := c.calcEAWithAddrSize(op, nextPC, asz)
	return c.readXMM(ea, op.Size)
}

func (c *CPU) execSSE(ins *Inst, nextPC uint64, asz uint8) error {
	switch ins.Op {
	case OpMOVDQU, OpMOVDQA, OpMOVUPS, OpMOVAPS:
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("sse read failed")
		}
		if ins.Ops[0].Kind == OperReg && ins.Ops[0].Reg >= XMM0 {
			c.XMM[ins.Ops[0].Reg-XMM0] = src
		} else {
			ea := c.calcEAWithAddrSize(&ins.Ops[0], nextPC, asz)
			if !c.writeXMM(ea, 16, src) {
				return fmt.Errorf("sse write failed")
			}
		}
		return nil

	case OpMOVD, OpMOVQ, OpMOVSD, OpMOVSS:
		sz := ins.OpSize
		if ins.Ops[0].Kind == OperReg && ins.Ops[0].Reg >= XMM0 {
			dstIdx := ins.Ops[0].Reg - XMM0
			src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
			if !ok {
				return fmt.Errorf("sse scalar read failed")
			}
			if ins.Op == OpMOVD || ins.Op == OpMOVQ {
				c.XMM[dstIdx][0] = maskSize(src[0], sz)
				c.XMM[dstIdx][1] = 0
			} else if sz == 4 {
				if ins.Ops[1].Kind == OperMem {
					c.XMM[dstIdx][0] = src[0] & 0xFFFFFFFF
					c.XMM[dstIdx][1] = 0
				} else {
					c.XMM[dstIdx][0] = (c.XMM[dstIdx][0] &^ 0xFFFFFFFF) | (src[0] & 0xFFFFFFFF)
				}
			} else {
				c.XMM[dstIdx][0] = src[0]
				if ins.Ops[1].Kind == OperMem {
					c.XMM[dstIdx][1] = 0
				}
			}
		} else {
			src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
			if !ok {
				return fmt.Errorf("sse store read failed")
			}
			if ins.Ops[0].Kind == OperReg {
				c.WriteReg(ins.Ops[0].Reg, sz, src[0])
			} else {
				ea := c.calcEAWithAddrSize(&ins.Ops[0], nextPC, asz)
				if !c.writeXMM(ea, sz, src) {
					return fmt.Errorf("sse store write failed")
				}
			}
		}
		return nil

	case OpPXOR:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("pxor read failed")
		}
		c.XMM[dstIdx][0] ^= src[0]
		c.XMM[dstIdx][1] ^= src[1]
		return nil

	case OpPOR:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("por read failed")
		}
		c.XMM[dstIdx][0] |= src[0]
		c.XMM[dstIdx][1] |= src[1]
		return nil

	case OpPAND:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("pand read failed")
		}
		c.XMM[dstIdx][0] &= src[0]
		c.XMM[dstIdx][1] &= src[1]
		return nil

	case OpPANDN:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("pandn read failed")
		}
		c.XMM[dstIdx][0] = (^c.XMM[dstIdx][0]) & src[0]
		c.XMM[dstIdx][1] = (^c.XMM[dstIdx][1]) & src[1]
		return nil

	case OpPCMPEQB:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("pcmpeqb read failed")
		}
		for half := 0; half < 2; half++ {
			a, b := c.XMM[dstIdx][half], src[half]
			var out uint64
			for i := 0; i < 8; i++ {
				sh := uint(i * 8)
				if ((a >> sh) & 0xFF) == ((b >> sh) & 0xFF) {
					out |= uint64(0xFF) << sh
				}
			}
			c.XMM[dstIdx][half] = out
		}
		return nil

	case OpPCMPEQD:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("pcmpeqd read failed")
		}
		for half := 0; half < 2; half++ {
			a, b := c.XMM[dstIdx][half], src[half]
			var out uint64
			if uint32(a) == uint32(b) {
				out |= 0xFFFFFFFF
			}
			if uint32(a>>32) == uint32(b>>32) {
				out |= 0xFFFFFFFF00000000
			}
			c.XMM[dstIdx][half] = out
		}
		return nil

	case OpPMOVMSKB:
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("pmovmskb read failed")
		}
		var mask uint64
		for i := 0; i < 8; i++ {
			if ((src[0] >> uint(i*8+7)) & 1) != 0 {
				mask |= 1 << uint(i)
			}
			if ((src[1] >> uint(i*8+7)) & 1) != 0 {
				mask |= 1 << uint(i+8)
			}
		}
		c.WriteReg(ins.Ops[0].Reg, 4, mask)
		return nil

	case OpPSHUFD:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("pshufd read failed")
		}
		imm := ins.Ops[2].Imm
		dwords := [4]uint32{
			uint32(src[0]), uint32(src[0] >> 32),
			uint32(src[1]), uint32(src[1] >> 32),
		}
		c.XMM[dstIdx][0] = uint64(dwords[imm&3]) | (uint64(dwords[(imm>>2)&3]) << 32)
		c.XMM[dstIdx][1] = uint64(dwords[(imm>>4)&3]) | (uint64(dwords[(imm>>6)&3]) << 32)
		return nil

	case OpPUNPCKLBW:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("punpcklbw read failed")
		}
		a, b := c.XMM[dstIdx][0], src[0]
		var lo, hi uint64
		for i := 0; i < 4; i++ {
			lo |= ((a >> uint(i*8)) & 0xFF) << uint(i*16)
			lo |= ((b >> uint(i*8)) & 0xFF) << uint(i*16+8)
			hi |= ((a >> uint((i+4)*8)) & 0xFF) << uint(i*16)
			hi |= ((b >> uint((i+4)*8)) & 0xFF) << uint(i*16+8)
		}
		c.XMM[dstIdx][0] = lo
		c.XMM[dstIdx][1] = hi
		return nil

	case OpPUNPCKLWD:
		dstIdx := ins.Ops[0].Reg - XMM0
		src, ok := c.readXMMOp(&ins.Ops[1], nextPC, asz)
		if !ok {
			return fmt.Errorf("punpcklwd read failed")
		}
		a, b := c.XMM[dstIdx][0], src[0]
		c.XMM[dstIdx][0] = (a & 0xFFFF) | ((b & 0xFFFF) << 16) | (((a >> 16) & 0xFFFF) << 32) | (((b >> 16) & 0xFFFF) << 48)
		c.XMM[dstIdx][1] = ((a >> 32) & 0xFFFF) | (((b >> 32) & 0xFFFF) << 16) | (((a >> 48) & 0xFFFF) << 32) | (((b >> 48) & 0xFFFF) << 48)
		return nil

	case OpPSLLQ:
		dstIdx := ins.Ops[0].Reg - XMM0
		cnt := uint(ins.Ops[1].Imm)
		if cnt >= 64 {
			c.XMM[dstIdx] = [2]uint64{0, 0}
		} else {
			c.XMM[dstIdx][0] <<= cnt
			c.XMM[dstIdx][1] <<= cnt
		}
		return nil

	case OpPSRLQ:
		dstIdx := ins.Ops[0].Reg - XMM0
		cnt := uint(ins.Ops[1].Imm)
		if cnt >= 64 {
			c.XMM[dstIdx] = [2]uint64{0, 0}
		} else {
			c.XMM[dstIdx][0] >>= cnt
			c.XMM[dstIdx][1] >>= cnt
		}
		return nil

	case OpPSLLDQ:
		dstIdx := ins.Ops[0].Reg - XMM0
		cnt := uint(ins.Ops[1].Imm)
		if cnt >= 16 {
			c.XMM[dstIdx] = [2]uint64{0, 0}
		} else if cnt >= 8 {
			c.XMM[dstIdx][1] = c.XMM[dstIdx][0] << ((cnt - 8) * 8)
			c.XMM[dstIdx][0] = 0
		} else if cnt > 0 {
			c.XMM[dstIdx][1] = (c.XMM[dstIdx][1] << (cnt * 8)) | (c.XMM[dstIdx][0] >> ((8 - cnt) * 8))
			c.XMM[dstIdx][0] <<= cnt * 8
		}
		return nil

	case OpPSRLDQ:
		dstIdx := ins.Ops[0].Reg - XMM0
		cnt := uint(ins.Ops[1].Imm)
		if cnt >= 16 {
			c.XMM[dstIdx] = [2]uint64{0, 0}
		} else if cnt >= 8 {
			c.XMM[dstIdx][0] = c.XMM[dstIdx][1] >> ((cnt - 8) * 8)
			c.XMM[dstIdx][1] = 0
		} else if cnt > 0 {
			c.XMM[dstIdx][0] = (c.XMM[dstIdx][0] >> (cnt * 8)) | (c.XMM[dstIdx][1] << ((8 - cnt) * 8))
			c.XMM[dstIdx][1] >>= cnt * 8
		}
		return nil
	}
	return nil
}
