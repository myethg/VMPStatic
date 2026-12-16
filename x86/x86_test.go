package x86

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"testing"
	"time"

	"github.com/notsnakesilent/VMPStatic/pe"
)

func TestDecodeVMPQuirks(t *testing.T) {
	// 1. Undocumented SAL /6 (C0/C1/D0/D1/D2/D3 with ModRM.reg == 6), including 66 prefix
	cases := []struct {
		name  string
		bytes []byte
		is64  bool
		op    OpKind
		sz    uint8
		len   uint8
	}{
		{"sal_ax_imm8_66_c1_f0_c9", []byte{0x66, 0xC1, 0xF0, 0xC9}, true, OpSHL, 2, 4},
		{"sal_eax_imm8_c1_f0_03", []byte{0xC1, 0xF0, 0x03}, true, OpSHL, 4, 3},
		{"sal_rax_imm8_48_c1_f0_05", []byte{0x48, 0xC1, 0xF0, 0x05}, true, OpSHL, 8, 4},
		{"sal_al_imm8_c0_f0_02", []byte{0xC0, 0xF0, 0x02}, true, OpSHL, 1, 3},
		{"sal_al_1_d0_f0", []byte{0xD0, 0xF0}, false, OpSHL, 1, 2},
		{"sal_eax_1_d1_f0", []byte{0xD1, 0xF0}, false, OpSHL, 4, 2},
		{"sal_al_cl_d2_f0", []byte{0xD2, 0xF0}, true, OpSHL, 1, 2},
		{"sal_rbx_cl_48_d3_f3", []byte{0x48, 0xD3, 0xF3}, true, OpSHL, 8, 3},
		{"bswap_r11_49_0f_cb", []byte{0x49, 0x0F, 0xCB}, true, OpBSWAP, 8, 3},
		{"shld_rax_rcx_cl_48_0f_a5_c8", []byte{0x48, 0x0F, 0xA5, 0xC8}, true, OpSHLD, 8, 4},
		{"shrd_edx_eax_4_0f_ac_c2_04", []byte{0x0F, 0xAC, 0xC2, 0x04}, false, OpSHRD, 4, 4},
		{"syscall_0f_05", []byte{0x0F, 0x05}, true, OpSYSCALL, 4, 2},
		{"rdtsc_0f_31", []byte{0x0F, 0x31}, true, OpRDTSC, 4, 2},
		{"cpuid_0f_a2", []byte{0x0F, 0xA2}, true, OpCPUID, 4, 2},
		{"xgetbv_0f_01_d0", []byte{0x0F, 0x01, 0xD0}, true, OpXGETBV, 4, 3},
		{"popcnt_f3_48_0f_b8_c1", []byte{0xF3, 0x48, 0x0F, 0xB8, 0xC1}, true, OpPOPCNT, 8, 5},
		{"gs_mov_rax_60", []byte{0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00}, true, OpMOV, 8, 9},
		{"fs_mov_eax_30", []byte{0x64, 0xA1, 0x30, 0x00, 0x00, 0x00}, false, OpMOV, 4, 6},
	}
	for _, tc := range cases {
		ins := Decode(tc.bytes, tc.is64)
		if ins.Op != tc.op || ins.Len != tc.len || ins.OpSize != tc.sz {
			t.Fatalf("%s: got op=%s len=%d sz=%d (%s), want op=%s len=%d sz=%d",
				tc.name, ins.Op, ins.Len, ins.OpSize, ins.String(0x1000), tc.op, tc.len, tc.sz)
		}
	}

	// 2. VMP 3.12 SIB with RIZ (REX.X=0, idx=4) vs R12 (REX.X=1, idx=4) and sign-extended disp32!
	// 4D 8D 94 22 F0 B7 ED FF => lea r10, [r10 + riz - 0x124810]
	insRIZ := Decode([]byte{0x4D, 0x8D, 0x94, 0x22, 0xF0, 0xB7, 0xED, 0xFF}, true)
	if insRIZ.Op != OpLEA || insRIZ.Len != 8 {
		t.Fatalf("RIZ decode failed: %+v", insRIZ)
	}
	if insRIZ.Ops[0].Reg != R10 || insRIZ.Ops[1].Base != R10 || insRIZ.Ops[1].Index != RegNone || insRIZ.Ops[1].Disp != -0x124810 {
		t.Fatalf("RIZ operands mismatch: %+v (str=%s)", insRIZ.Ops[1], insRIZ.String(0))
	}

	// 4F 8D 94 22 F0 B7 ED FF => lea r10, [r10 + r12 - 0x124810] (REX.X=1 -> R12!)
	insR12 := Decode([]byte{0x4F, 0x8D, 0x94, 0x22, 0xF0, 0xB7, 0xED, 0xFF}, true)
	if insR12.Op != OpLEA || insR12.Ops[1].Base != R10 || insR12.Ops[1].Index != R12 || insR12.Ops[1].Disp != -0x124810 {
		t.Fatalf("R12 SIB operands mismatch: %+v (str=%s)", insR12.Ops[1], insR12.String(0))
	}
}

func TestCPUAluAndFlags(t *testing.T) {
	cpu := NewCPU(nil, false)
	cpu.Is64 = true

	// ADD overflow & carry tests
	res := cpu.doAdd(0x7FFFFFFF, 1, 0, 4)
	if res != 0x80000000 {
		t.Fatalf("add32 res = 0x%x", res)
	}
	if (cpu.Flags&FlagOF) == 0 || (cpu.Flags&FlagSF) == 0 || (cpu.Flags&FlagCF) != 0 || (cpu.Flags&FlagZF) != 0 || (cpu.Flags&FlagAF) == 0 {
		t.Fatalf("add32 flags mismatch: 0x%x", cpu.Flags)
	}

	res = cpu.doAdd(0xFFFFFFFFFFFFFFFF, 1, 0, 8)
	if res != 0 || (cpu.Flags&FlagCF) == 0 || (cpu.Flags&FlagZF) == 0 || (cpu.Flags&FlagPF) == 0 || (cpu.Flags&FlagOF) != 0 {
		t.Fatalf("add64 carry/zero flags mismatch: res=0x%x flags=0x%x", res, cpu.Flags)
	}

	// SUB borrow & signed overflow
	res = cpu.doSub(0x80, 1, 0, 1)
	if res != 0x7F || (cpu.Flags&FlagOF) == 0 || (cpu.Flags&FlagSF) != 0 || (cpu.Flags&FlagCF) != 0 {
		t.Fatalf("sub8 flags mismatch: res=0x%x flags=0x%x", res, cpu.Flags)
	}
	res = cpu.doSub(0, 1, 0, 4)
	if res != 0xFFFFFFFF || (cpu.Flags&FlagCF) == 0 || (cpu.Flags&FlagSF) == 0 || (cpu.Flags&FlagOF) != 0 {
		t.Fatalf("sub32 borrow flags mismatch: res=0x%x flags=0x%x", res, cpu.Flags)
	}

	// INC / DEC must preserve CF!
	cpu.Flags |= FlagCF
	res = cpu.doInc(0x7F, 1)
	if res != 0x80 || (cpu.Flags&FlagCF) == 0 || (cpu.Flags&FlagOF) == 0 || (cpu.Flags&FlagSF) == 0 {
		t.Fatalf("inc8 preserve CF failed: res=0x%x flags=0x%x", res, cpu.Flags)
	}
	cpu.Flags &^= FlagCF
	res = cpu.doDec(0, 4)
	if res != 0xFFFFFFFF || (cpu.Flags&FlagCF) != 0 || (cpu.Flags&FlagSF) == 0 {
		t.Fatalf("dec32 preserve CF failed: res=0x%x flags=0x%x", res, cpu.Flags)
	}

	// Shifts & rotates (SHL, SHR, SAR, ROL, ROR, RCL, RCR, SHLD, SHRD)
	res = cpu.doShift(OpSHL, 0x80000001, 1, 4)
	if res != 2 || (cpu.Flags&FlagCF) == 0 || (cpu.Flags&FlagOF) == 0 {
		t.Fatalf("shl32 failed: res=0x%x flags=0x%x", res, cpu.Flags)
	}
	res = cpu.doShift(OpSAR, 0x80000001, 1, 4)
	if res != 0xC0000000 || (cpu.Flags&FlagCF) == 0 || (cpu.Flags&FlagOF) != 0 {
		t.Fatalf("sar32 failed: res=0x%x flags=0x%x", res, cpu.Flags)
	}
	res = cpu.doShift(OpROL, 0x80000001, 1, 4)
	if res != 3 || (cpu.Flags&FlagCF) == 0 {
		t.Fatalf("rol32 failed: res=0x%x flags=0x%x", res, cpu.Flags)
	}
	cpu.Flags |= FlagCF
	res = cpu.doShift(OpRCL, 0x40, 1, 1)
	if res != 0x81 || (cpu.Flags&FlagCF) != 0 {
		t.Fatalf("rcl8 failed: res=0x%x flags=0x%x", res, cpu.Flags)
	}
	res = cpu.doDoubleShift(true, 0x12345678, 0xABCDEF01, 8, 4)
	if res != 0x345678AB {
		t.Fatalf("shld32 failed: got 0x%x", res)
	}
	res = cpu.doDoubleShift(false, 0x12345678, 0xABCDEF01, 8, 4)
	if res != 0x01123456 {
		t.Fatalf("shrd32 failed: got 0x%x", res)
	}

	// Execute a small real x64 machine code snippet (SAL /6 + LEA RIZ + PUSHFQ/POPFQ + CMOV + BSWAP)
	code := []byte{
		0x48, 0xC7, 0xC0, 0x05, 0x00, 0x00, 0x00, // mov rax, 5
		0x48, 0xC1, 0xF0, 0x03,                   // sal rax, 3  (undocumented /6 -> 40)
		0x4D, 0x8D, 0x94, 0x22, 0xF0, 0xFF, 0xFF, 0xFF, // lea r10, [r10 + riz - 0x10]
		0x9C,       // pushfq
		0x5B,       // pop rbx
		0x48, 0x0F, 0xC8, // bswap rax
		0x90,       // nop
	}
	cpu.ImgBase = 0x100000
	cpu.ImgMem = code
	cpu.Cache = newDecodeCacheFromSlice(cpu.ImgBase, true, cpu.ImgMem)
	cpu.Regs[R10] = 0x1000
	cpu.RIP = cpu.ImgBase
	if _, err := cpu.Run(6); err != nil {
		t.Fatalf("snippet Run failed: %v", err)
	}
	if cpu.Regs[R10] != 0x0FF0 {
		t.Fatalf("LEA RIZ R10 = 0x%x, want 0xff0", cpu.Regs[R10])
	}
	if cpu.Regs[RAX] != 0x2800000000000000 {
		t.Fatalf("SAL/6 + BSWAP RAX = 0x%x, want 0x2800000000000000", cpu.Regs[RAX])
	}
	if (cpu.Regs[RBX] & FlagPF) == 0 { // 40 = 0x28 (2 bits -> even parity!)
		t.Fatalf("PUSHFQ captured PF=0 for 0x28 (flags=0x%x)", cpu.Regs[RBX])
	}
}

func TestCPUZeroAllocStep(t *testing.T) {
	// Verify hot Step() loop allocates ZERO heap bytes!
	code := []byte{
		0x48, 0x83, 0xC0, 0x01, // add rax, 1
		0x48, 0x31, 0xC3,       // xor rbx, rax
		0x48, 0xFF, 0xC9,       // dec rcx
		0x75, 0xF4,             // jne -12
		0x90,                   // nop
	}
	cpu := NewCPU(nil, false)
	cpu.Is64 = true
	cpu.ImgBase = 0x140001000
	cpu.ImgMem = code
	cpu.Cache = newDecodeCacheFromSlice(cpu.ImgBase, true, cpu.ImgMem)

	// Warm up decode cache (loop runs 10*4 = 40 steps + 1 nop = 41 steps)
	cpu.Regs[RCX] = 10
	cpu.RIP = cpu.ImgBase
	if _, err := cpu.Run(41); err != nil {
		t.Fatalf("warmup failed: %v", err)
	}

	allocs := testing.AllocsPerRun(50, func() {
		cpu.Regs[RCX] = 50
		cpu.RIP = cpu.ImgBase
		_, _ = cpu.Run(200)
	})
	if allocs != 0 {
		t.Fatalf("hot CPU.Run allocated %.1f times per run; want 0!", allocs)
	}
}

func TestCPUImgRO(t *testing.T) {
	buf := make([]byte, 0x100)
	binary.LittleEndian.PutUint64(buf[0x20:], 0x1122334455667788)
	cpu := NewCPU(nil, false)
	cpu.Is64 = true
	cpu.ImgBase = 0x140000000
	cpu.ImgMem = buf
	cpu.ImgRO = true

	var hookSeen bool
	cpu.OnMemWrite = func(c *CPU, addr uint64, sz uint8, val uint64) {
		hookSeen = true
	}
	cpu.WriteMem(0x140000020, 8, 0xDEADBEEF)
	if !hookSeen {
		t.Fatalf("OnMemWrite did not fire")
	}
	if got := binary.LittleEndian.Uint64(buf[0x20:]); got != 0x1122334455667788 {
		t.Fatalf("ImgRO allowed mutation: got 0x%x", got)
	}
}

type manifestDoc struct {
	Samples []struct {
		ID            string   `json:"id"`
		Arch          string   `json:"arch"`
		RawPath       string   `json:"raw_path"`
		ProtectedPath string   `json:"protected_path"`
		Options       []string `json:"vmp_options_flags"`
	} `json:"samples"`
}

func TestWinEnvRunToOEPCorpus(t *testing.T) {
	mdata, err := os.ReadFile("/home/mye/vmp_samples/manifest.json")
	if err != nil {
		t.Skipf("sample corpus not present: %v", err)
	}
	var doc manifestDoc
	if err := json.Unmarshal(mdata, &doc); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}

	// Test representative x64 & x86 VMP 3.12 samples covering:
	// - IAT-only x64 & x86 (11, 12)
	// - Pack-only x64 & x86 (01, 02)
	// - Pack+IAT x64 & x86 (08, 09)
	// - Pack+IAT+MemoryProtection+ResourceProtection+StripFixups x64 (14)
	// - Pack+IAT+CheckDebugger+CheckVM+RandSec x86 (20)
	targetIDs := map[string]bool{
		"11_iat_only_nasm_x64":               true,
		"12_iat_only_nasm_x86":               true,
		"01_pack_nasm_x64":                   true,
		"02_pack_nasm_x86":                   true,
		"08_pack_iat_nasm_x64":               true,
		"09_pack_iat_nasm_x86":               true,
		"14_pack_iat_mem_rsrc_nasm_x64":      true,
		"20_pack_randsec_masm_x86":           true,
	}

	for _, s := range doc.Samples {
		if !targetIDs[s.ID] {
			continue
		}
		s := s
		t.Run(s.ID, func(t *testing.T) {
			rawBytes, err := os.ReadFile(s.RawPath)
			if err != nil {
				t.Fatalf("read raw: %v", err)
			}
			rawImg, err := pe.Parse(rawBytes)
			if err != nil {
				t.Fatalf("parse raw: %v", err)
			}

			protBytes, err := os.ReadFile(s.ProtectedPath)
			if err != nil {
				t.Fatalf("read prot: %v", err)
			}
			protImg, err := pe.Parse(protBytes)
			if err != nil {
				t.Fatalf("parse prot: %v", err)
			}

			t0 := time.Now()
			env := NewWinEnv(protImg)
			err = env.RunToOEP(3_000_000_000)
			dt := time.Since(t0)
			if err != nil {
				t.Fatalf("RunToOEP failed after %v (%d steps): %v", dt, env.CPU.Steps, err)
			}
			if !env.ReachedOEP {
				t.Fatalf("ReachedOEP=false after %v", dt)
			}
			if env.OEP != rawImg.EntryPoint {
				t.Fatalf("OEP mismatch: got 0x%x, want raw 0x%x (steps=%d, elapsed=%v)",
					env.OEP, rawImg.EntryPoint, env.CPU.Steps, dt)
			}
			mips := float64(env.CPU.Steps) / dt.Seconds() / 1e6
			t.Logf("%s: OEP=0x%x EXACT MATCH in %v (%d steps, %.1f MIPS, writtenSlots=%d, unpackedSecs=%d)",
				s.ID, env.OEP, dt.Round(time.Millisecond), env.CPU.Steps, mips, len(env.WrittenSlots), len(env.UnpackedSecs))
		})
	}
}
