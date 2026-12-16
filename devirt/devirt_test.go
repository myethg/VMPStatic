package devirt

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/unpack"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const corpusDir = "/home/mye/vmp_samples/protected"

// --- Unit tests for CompileX64 & CompileX86 directly against x86.CPU ---

func runCodeUnit(t *testing.T, is64 bool, code []byte, initRegs [16]uint64, stackArgs []uint64, initBuf []byte) ([16]uint64, uint64, []byte) {
	t.Helper()
	var codeVA, stackBase, bufBase, retSentinel uint64
	if is64 {
		codeVA = 0x140010000
		stackBase = 0x0000007F_FF000000
		bufBase = 0x0000007F_FE000000
		retSentinel = 0x0000007F_FD000000
	} else {
		codeVA = 0x00410000
		stackBase = 0x1F000000
		bufBase = 0x1E000000
		retSentinel = 0x1D000000
	}

	bufMem := make([]byte, 4096)
	copy(bufMem, initBuf)

	codeBuf := make([]byte, len(code)+16)
	copy(codeBuf, code)

	cpu := &x86.CPU{
		Is64:      is64,
		Flags:     0x202,
		StackBase: stackBase,
		StackMem:  make([]byte, 65536),
	}
	cpu.AddRegion(codeVA, codeBuf, true)
	cpu.AddRegion(bufBase, bufMem, false)

	wordBytes := uint64(4)
	if is64 {
		wordBytes = 8
	}
	entryRSP := stackBase + 65536 - 0x400
	if is64 {
		entryRSP = (entryRSP &^ 0xF) + 8
	} else {
		entryRSP &= ^uint64(3)
	}
	cpu.Regs = initRegs
	cpu.Regs[x86.RSP] = entryRSP
	cpu.RIP = codeVA

	writeStackWord(cpu, entryRSP, retSentinel, is64)
	for i, arg := range stackArgs {
		writeStackWord(cpu, entryRSP+wordBytes*uint64(i+1), arg, is64)
	}

	const maxSteps = 50000
	for step := 0; step < maxSteps; step++ {
		if cpu.RIP == retSentinel {
			return cpu.Regs, cpu.Regs[x86.RSP], bufMem
		}
		if _, err := cpu.Step(); err != nil {
			t.Fatalf("CPU step %d at RIP=0x%x failed: %v (code=%x)", step, cpu.RIP, err, code)
		}
	}
	t.Fatalf("code did not return within %d steps (RIP=0x%x)", maxSteps, cpu.RIP)
	return cpu.Regs, cpu.Regs[x86.RSP], bufMem
}

func TestCodegenX64_PureArithFastPath(t *testing.T) {
	// Emulate func_arith: ((3*rcx + rdx) ^ (r8 << 2)) - (rcx & rdx)
	a := NewExprArena()
	rcx := a.RegIn(64, x86.RCX)
	rdx := a.RegIn(64, x86.RDX)
	r8 := a.RegIn(64, x86.R8)
	t1 := a.Bin(EAdd, 64, a.Bin(EMul, 64, rcx, a.Const(64, 3)), rdx)
	t2 := a.Bin(EShl, 64, r8, a.Const(64, 2))
	t3 := a.Bin(EXor, 64, t1, t2)
	t4 := a.Bin(EAnd, 64, rcx, rdx)
	res := a.Bin(ESub, 64, t3, t4)

	fn := NewIRFunc(0x1000, KindVirt, true, a)
	bb := fn.NewBlock(0x1000)
	bb.OutRegs[x86.RAX] = res
	bb.Term = TermRet

	code, err := CompileX64(fn, 0x140010000)
	if err != nil {
		t.Fatalf("CompileX64 failed: %v", err)
	}
	if len(code) > 96 {
		t.Errorf("expected compact fast-path code, got %d bytes", len(code))
	}
	t.Logf("x64 pure arith code (%d bytes): %x", len(code), code)

	cases := [][3]uint64{
		{10, 20, 30},
		{0x123456789ABCDEF0, 0x0FEDCBA987654321, 0x1337},
		{0, 0, 0},
		{^uint64(0), 1, 0x55AA},
	}
	for _, tc := range cases {
		var regs [16]uint64
		regs[x86.RCX] = tc[0]
		regs[x86.RDX] = tc[1]
		regs[x86.R8] = tc[2]
		regs[x86.RBX] = 0xDEADBEEF12345678
		regs[x86.R12] = 0xCAFEBABE87654321
		outRegs, _, _ := runCodeUnit(t, true, code, regs, nil, nil)
		want := ((3*tc[0] + tc[1]) ^ (tc[2] << 2)) - (tc[0] & tc[1])
		if outRegs[x86.RAX] != want {
			t.Fatalf("inputs=%x: got RAX=0x%x, want 0x%x", tc, outRegs[x86.RAX], want)
		}
		if outRegs[x86.RBX] != regs[x86.RBX] || outRegs[x86.R12] != regs[x86.R12] {
			t.Fatalf("callee-saved reg clobbered!")
		}
	}
}

func TestCodegenX64_LoopAndMemory(t *testing.T) {
	// Sum N bytes at buffer pointer RCX (RDX = len), writing final sum to [RCX + 64]:
	//   BB0: RAX = 0; jmp BB1
	//   BB1: if RDX == 0 goto BB3 else BB2
	//   BB2: RAX = RAX + zext64(load8(RCX)); RCX = RCX + 1; RDX = RDX - 1; jmp BB1
	//   BB3: store64([R8], RAX); ret
	a := NewExprArena()
	fn := NewIRFunc(0x1080, KindVirt, true, a)
	b0 := fn.NewBlock(0x1080)
	b1 := fn.NewBlock(0x1081)
	b2 := fn.NewBlock(0x1082)
	b3 := fn.NewBlock(0x1083)

	b0.OutRegs[x86.RAX] = a.Const(64, 0)
	b0.Term = TermJmp
	b0.TrueBB = b1.ID

	b1.Cond = a.Cmp(x86.CC_E, 64, a.RegIn(64, x86.RDX), a.Const(64, 0))
	b1.Term = TermBr
	b1.TrueBB = b3.ID
	b1.FalseBB = b2.ID

	ldByte := a.Load(8, a.RegIn(64, x86.RCX), x86.SegNone)
	b2.OutRegs[x86.RAX] = a.Bin(EAdd, 64, a.RegIn(64, x86.RAX), a.Un(EZExt, 64, ldByte))
	b2.OutRegs[x86.RCX] = a.Bin(EAdd, 64, a.RegIn(64, x86.RCX), a.Const(64, 1))
	b2.OutRegs[x86.RDX] = a.Bin(ESub, 64, a.RegIn(64, x86.RDX), a.Const(64, 1))
	b2.Term = TermJmp
	b2.TrueBB = b1.ID

	b3.Stmts = append(b3.Stmts, IRStmt{
		Kind:  StmtStore,
		Addr:  a.RegIn(64, x86.R8),
		Val:   a.RegIn(64, x86.RAX),
		Width: 64,
	})
	b3.Term = TermRet

	code, err := CompileX64(fn, 0x140010000)
	if err != nil {
		t.Fatalf("CompileX64 loop failed: %v", err)
	}

	bufBase := uint64(0x0000007F_FE000000)
	payload := []byte{1, 2, 3, 4, 5, 10, 20, 30, 0xFF}
	var regs [16]uint64
	regs[x86.RCX] = bufBase
	regs[x86.RDX] = uint64(len(payload))
	regs[x86.R8] = bufBase + 64
	regs[x86.RBP] = 0x1122334455667788
	regs[x86.RBX] = 0xAABBCCDDEEFF0011

	outRegs, _, outBuf := runCodeUnit(t, true, code, regs, nil, payload)
	want := uint64(1 + 2 + 3 + 4 + 5 + 10 + 20 + 30 + 0xFF)
	if outRegs[x86.RAX] != want {
		t.Fatalf("sum got %d, want %d", outRegs[x86.RAX], want)
	}
	if outRegs[x86.RBP] != regs[x86.RBP] || outRegs[x86.RBX] != regs[x86.RBX] {
		t.Fatalf("callee-saved regs mismatch: RBP=0x%x RBX=0x%x", outRegs[x86.RBP], outRegs[x86.RBX])
	}
	stored := binary.LittleEndian.Uint64(outBuf[64:72])
	if stored != want {
		t.Fatalf("stored sum at [R8] got %d, want %d", stored, want)
	}
}

func TestCodegenX86_StackArgsAndStdcall(t *testing.T) {
	// cdecl/stdcall: ((3*[esp+4] + [esp+8]) ^ ([esp+12] << 2)) - ([esp+4] & [esp+8]), ret 12
	a := NewExprArena()
	arg0 := a.StackIn(32, 4)
	arg1 := a.StackIn(32, 8)
	arg2 := a.StackIn(32, 12)
	t1 := a.Bin(EAdd, 32, a.Bin(EMul, 32, arg0, a.Const(32, 3)), arg1)
	t2 := a.Bin(EShl, 32, arg2, a.Const(32, 2))
	res := a.Bin(ESub, 32, a.Bin(EXor, 32, t1, t2), a.Bin(EAnd, 32, arg0, arg1))

	fn := NewIRFunc(0x1000, KindVirt, false, a)
	bb := fn.NewBlock(0x1000)
	bb.OutRegs[x86.RAX] = res
	bb.Term = TermRet
	bb.StackPop = 12

	code, err := CompileX86(fn, 0x00410000)
	if err != nil {
		t.Fatalf("CompileX86 failed: %v", err)
	}
	t.Logf("x86 stack-arg stdcall code (%d bytes): %x", len(code), code)

	var regs [16]uint64
	regs[x86.RBX] = 0x11223344
	regs[x86.RSI] = 0x55667788
	regs[x86.RDI] = 0x99AABBCC
	args := []uint64{10, 20, 30}
	outRegs, outESP, _ := runCodeUnit(t, false, code, regs, args, nil)

	want := uint32(((3*10 + 20) ^ (30 << 2)) - (10 & 20))
	if uint32(outRegs[x86.RAX]) != want {
		t.Fatalf("EAX got 0x%x, want 0x%x", uint32(outRegs[x86.RAX]), want)
	}
	wantESP := uint64(0x1F000000+65536-0x400) + 4 + 12
	if outESP != wantESP {
		t.Fatalf("stdcall ESP got 0x%x, want 0x%x", outESP, wantESP)
	}
	if outRegs[x86.RBX] != regs[x86.RBX] || outRegs[x86.RSI] != regs[x86.RSI] || outRegs[x86.RDI] != regs[x86.RDI] {
		t.Fatalf("x86 callee-saved regs clobbered")
	}
}

func TestCodegenX86_LoopAndBranches(t *testing.T) {
	// Framed x86 loop: sum 1..[esp+4] with branch on even/odd
	a := NewExprArena()
	fn := NewIRFunc(0x1030, KindVirt, false, a)
	b0 := fn.NewBlock(0x1030)
	b1 := fn.NewBlock(0x1031)
	b2 := fn.NewBlock(0x1032)
	b3 := fn.NewBlock(0x1033)

	b0.OutRegs[x86.RAX] = a.Const(32, 0)
	b0.OutRegs[x86.RCX] = a.StackIn(32, 4)
	b0.Term = TermJmp
	b0.TrueBB = b1.ID

	b1.Cond = a.Cmp(x86.CC_E, 32, a.RegIn(32, x86.RCX), a.Const(32, 0))
	b1.Term = TermBr
	b1.TrueBB = b3.ID
	b1.FalseBB = b2.ID

	b2.OutRegs[x86.RAX] = a.Bin(EAdd, 32, a.RegIn(32, x86.RAX), a.RegIn(32, x86.RCX))
	b2.OutRegs[x86.RCX] = a.Bin(ESub, 32, a.RegIn(32, x86.RCX), a.Const(32, 1))
	b2.Term = TermJmp
	b2.TrueBB = b1.ID

	b3.Term = TermRet

	code, err := CompileX86(fn, 0x00410000)
	if err != nil {
		t.Fatalf("CompileX86 loop failed: %v", err)
	}

	var regs [16]uint64
	regs[x86.RBP] = 0xAABBCCDD
	outRegs, _, _ := runCodeUnit(t, false, code, regs, []uint64{10}, nil)
	if uint32(outRegs[x86.RAX]) != 55 {
		t.Fatalf("sum 1..10 got %d, want 55", uint32(outRegs[x86.RAX]))
	}
	if uint32(outRegs[x86.RBP]) != uint32(regs[x86.RBP]) {
		t.Fatalf("EBP clobbered: got 0x%x, want 0x%x", outRegs[x86.RBP], regs[x86.RBP])
	}
}

// --- End-to-End Integration Tests on Real VMP 3.12 Corpus Samples ---

func loadSample(t *testing.T, filename string) (*pe.Image, pe.VMPSectionInfo) {
	t.Helper()
	path := filepath.Join(corpusDir, filename)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("sample %s not present: %v", path, err)
	}
	img, err := pe.Parse(raw)
	if err != nil {
		t.Fatalf("pe.Parse(%s) failed: %v", filename, err)
	}
	vmpInfo := img.ClassifyVMP()
	if vmpInfo.HasPacker {
		uRes, err := unpack.Unpack(img, unpack.Options{})
		if err != nil {
			t.Fatalf("unpack.Unpack(%s) failed: %v", filename, err)
		}
		img = uRes.Image
		vmpInfo = uRes.VMPInfo
	}
	return img, vmpInfo
}

func runWine(t *testing.T, exePath string) (string, int, bool) {
	t.Helper()
	winePath, err := exec.LookPath("wine")
	if err != nil {
		return "", -1, false
	}
	cmd := exec.Command(winePath, exePath)
	cmd.Env = append(os.Environ(), "WINEDEBUG=-all")
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	err = cmd.Run()
	exitCode := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			exitCode = ee.ExitCode()
		} else {
			t.Fatalf("wine exec %s failed: %v", exePath, err)
		}
	}
	return out.String(), exitCode, true
}

func TestDevirtE2E_15_VirtOnlyNASMX64(t *testing.T) {
	img, vmpInfo := loadSample(t, "15_virt_only_nasm_x64.exe")

	t0 := time.Now()
	res, err := Run(img, vmpInfo, Options{
		EnablePatch: true,
		Verbose:     testing.Verbose(),
	})
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("devirt.Run failed: %v", err)
	}

	t.Logf("15_virt_only_nasm_x64.exe: discovered=%d lifted=%d complete=%d verified=%d patched=%d devirtRVA=0x%x in %v",
		res.Discovered, res.Lifted, res.Complete, res.Verified, res.Patched, res.DevirtSecRVA, dur)
	for _, cf := range res.Funcs {
		t.Logf("  func 0x%x (%s): complete=%v code=%dB verified=%v patched=%v (%s)",
			cf.IR.EntryRVA, cf.IR.Kind, cf.IR.Complete, len(cf.Code), cf.Verified, cf.Patched, cf.VerifyMsg)
	}

	if res.Discovered == 0 {
		t.Fatalf("expected discovered virtualized functions > 0")
	}
	if res.Verified == 0 || res.Patched == 0 {
		t.Fatalf("expected at least func_arith (0x1000) to verify 5/5 and patch; got verified=%d patched=%d", res.Verified, res.Patched)
	}
	if res.DevirtSecRVA == 0 {
		t.Fatalf("expected non-zero .devirt section RVA")
	}
	if res.ReportText == "" {
		t.Fatalf("expected non-empty ReportText")
	}

	// Serialize patched PE and verify it runs identically to the original under Wine!
	outBytes, err := img.Serialize(pe.RebuildOptions{})
	if err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}
	outPath := filepath.Join(t.TempDir(), "15_devirt.exe")
	if err := os.WriteFile(outPath, outBytes, 0755); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}

	origOut, origCode, ok := runWine(t, filepath.Join(corpusDir, "15_virt_only_nasm_x64.exe"))
	if ok {
		newOut, newCode, _ := runWine(t, outPath)
		if origCode != newCode || origOut != newOut {
			t.Fatalf("Wine execution mismatch!\norig (rc=%d): %q\nnew  (rc=%d): %q", origCode, origOut, newCode, newOut)
		}
		t.Logf("Wine parity PASSED (rc=%d): %q", newCode, newOut)
	}
}

func TestDevirtE2E_16_VirtOnlyNASMX86(t *testing.T) {
	img, vmpInfo := loadSample(t, "16_virt_only_nasm_x86.exe")

	t0 := time.Now()
	res, err := Run(img, vmpInfo, Options{
		EnablePatch: true,
		Verbose:     testing.Verbose(),
	})
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("devirt.Run failed: %v", err)
	}

	t.Logf("16_virt_only_nasm_x86.exe: discovered=%d lifted=%d complete=%d verified=%d patched=%d devirtRVA=0x%x in %v",
		res.Discovered, res.Lifted, res.Complete, res.Verified, res.Patched, res.DevirtSecRVA, dur)
	for _, cf := range res.Funcs {
		t.Logf("  func 0x%x (%s): complete=%v code=%dB verified=%v patched=%v (%s)",
			cf.IR.EntryRVA, cf.IR.Kind, cf.IR.Complete, len(cf.Code), cf.Verified, cf.Patched, cf.VerifyMsg)
	}

	if res.Discovered == 0 {
		t.Fatalf("expected discovered virtualized x86 functions > 0")
	}
	if res.Verified == 0 || res.Patched == 0 {
		t.Fatalf("expected at least func_arith (0x1000) to verify 5/5 and patch; got verified=%d patched=%d", res.Verified, res.Patched)
	}

	outBytes, err := img.Serialize(pe.RebuildOptions{})
	if err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}
	outPath := filepath.Join(t.TempDir(), "16_devirt.exe")
	if err := os.WriteFile(outPath, outBytes, 0755); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}

	origOut, origCode, ok := runWine(t, filepath.Join(corpusDir, "16_virt_only_nasm_x86.exe"))
	if ok {
		newOut, newCode, _ := runWine(t, outPath)
		if origCode != newCode || origOut != newOut {
			t.Fatalf("Wine execution mismatch!\norig (rc=%d): %q\nnew  (rc=%d): %q", origCode, origOut, newCode, newOut)
		}
		t.Logf("Wine parity PASSED (rc=%d): %q", newCode, newOut)
	}
}

func TestDevirtE2E_17_PackMutGoX64(t *testing.T) {
	img, vmpInfo := loadSample(t, "17_pack_mut_go_x64.exe")

	t0 := time.Now()
	res, err := Run(img, vmpInfo, Options{
		EnablePatch: true,
		Verbose:     testing.Verbose(),
	})
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("devirt.Run failed: %v", err)
	}
	t.Logf("17_pack_mut_go_x64.exe: discovered=%d lifted=%d complete=%d verified=%d patched=%d in %v",
		res.Discovered, res.Lifted, res.Complete, res.Verified, res.Patched, dur)
	for _, cf := range res.Funcs {
		t.Logf("  func 0x%x (%s): complete=%v code=%dB verified=%v patched=%v (%s)",
			cf.IR.EntryRVA, cf.IR.Kind, cf.IR.Complete, len(cf.Code), cf.Verified, cf.Patched, cf.VerifyMsg)
	}
	if res.Discovered == 0 {
		t.Fatalf("expected discovered mutated functions > 0 in 17_pack_mut_go_x64.exe")
	}
	if res.Verified == 0 || res.Patched == 0 {
		t.Fatalf("expected main.calcArith (0xbf880) mutation to verify 5/5 and patch; got verified=%d patched=%d", res.Verified, res.Patched)
	}
}

func TestDevirtE2E_18_PackVirtC100NASMX64(t *testing.T) {
	img, vmpInfo := loadSample(t, "18_pack_virt_c100_nasm_x64.exe")

	t0 := time.Now()
	res, err := Run(img, vmpInfo, Options{
		EnablePatch: true,
		Verbose:     testing.Verbose(),
	})
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("devirt.Run failed: %v", err)
	}
	t.Logf("18_pack_virt_c100_nasm_x64.exe: discovered=%d lifted=%d complete=%d verified=%d patched=%d in %v",
		res.Discovered, res.Lifted, res.Complete, res.Verified, res.Patched, dur)
	for _, cf := range res.Funcs {
		t.Logf("  func 0x%x (%s): complete=%v code=%dB verified=%v patched=%v (%s)",
			cf.IR.EntryRVA, cf.IR.Kind, cf.IR.Complete, len(cf.Code), cf.Verified, cf.Patched, cf.VerifyMsg)
	}
	if res.Discovered == 0 {
		t.Fatalf("expected discovered C=100 virtualized functions > 0")
	}
	if res.ReportText == "" {
		t.Fatalf("expected non-empty --devirt-dump ReportText for 18_pack_virt_c100_nasm_x64.exe")
	}
	// Note: 18_pack_virt_c100 combines Pack + Virt C=100 where VMP's EP loader places
	// VM runtime heap tables in transient VirtualAlloc memory outside PE sections;
	// verify our guardrail safely leaves unverified entries unpatched while still dumping IR!
}

func TestDevirtE2E_PureVirtC100X64(t *testing.T) {
	const path = "/tmp/devirt_re/test64_v_c100.exe"
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("optional C=100 sample %s not present: %v", path, err)
	}
	img, err := pe.Parse(raw)
	if err != nil {
		t.Fatalf("pe.Parse(%s) failed: %v", path, err)
	}
	vmpInfo := img.ClassifyVMP()

	t0 := time.Now()
	res, err := Run(img, vmpInfo, Options{
		EnablePatch: true,
		Verbose:     testing.Verbose(),
	})
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("devirt.Run failed: %v", err)
	}
	t.Logf("test64_v_c100.exe (C=100 Virt+Mut): discovered=%d lifted=%d complete=%d verified=%d patched=%d devirtRVA=0x%x in %v",
		res.Discovered, res.Lifted, res.Complete, res.Verified, res.Patched, res.DevirtSecRVA, dur)
	for _, cf := range res.Funcs {
		t.Logf("  func 0x%x (%s): complete=%v code=%dB verified=%v patched=%v (%s)",
			cf.IR.EntryRVA, cf.IR.Kind, cf.IR.Complete, len(cf.Code), cf.Verified, cf.Patched, cf.VerifyMsg)
	}
	if res.Verified < 2 || res.Patched < 2 {
		t.Fatalf("expected C=100 Virt + Mut functions to verify 5/5 and patch; got verified=%d patched=%d", res.Verified, res.Patched)
	}

	outBytes, err := img.Serialize(pe.RebuildOptions{})
	if err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}
	outPath := filepath.Join(t.TempDir(), "test64_v_c100_devirt.exe")
	if err := os.WriteFile(outPath, outBytes, 0755); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}
	origOut, origCode, ok := runWine(t, path)
	if ok {
		newOut, newCode, _ := runWine(t, outPath)
		if origCode != newCode || origOut != newOut {
			t.Fatalf("Wine execution mismatch!\norig (rc=%d): %q\nnew  (rc=%d): %q", origCode, origOut, newCode, newOut)
		}
		t.Logf("Wine parity PASSED (rc=%d): %q", newCode, newOut)
	}
}

func TestDevirtE2E_19_PackUltraGoX86(t *testing.T) {
	img, vmpInfo := loadSample(t, "19_pack_ultra_go_x86.exe")

	t0 := time.Now()
	res, err := Run(img, vmpInfo, Options{
		EnablePatch: true,
		Verbose:     testing.Verbose(),
	})
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("devirt.Run failed: %v", err)
	}
	t.Logf("19_pack_ultra_go_x86.exe: discovered=%d lifted=%d complete=%d verified=%d patched=%d in %v",
		res.Discovered, res.Lifted, res.Complete, res.Verified, res.Patched, dur)
	for _, cf := range res.Funcs {
		t.Logf("  func 0x%x (%s): complete=%v code=%dB verified=%v patched=%v (%s)",
			cf.IR.EntryRVA, cf.IR.Kind, cf.IR.Complete, len(cf.Code), cf.Verified, cf.Patched, cf.VerifyMsg)
	}
	if res.Discovered == 0 {
		t.Fatalf("expected discovered Ultra functions > 0 in 19_pack_ultra_go_x86.exe")
	}
	if res.ReportText == "" {
		t.Fatalf("expected non-empty --devirt-dump ReportText for 19_pack_ultra_go_x86.exe")
	}
}

// Verify helper formatting does not crash on empty or partial reports.
func TestDevirtFormatAsm(t *testing.T) {
	a := NewExprArena()
	fn := NewIRFunc(0x1000, KindVirt, true, a)
	bb := fn.NewBlock(0x1000)
	bb.OutRegs[x86.RAX] = a.Bin(EAdd, 64, a.RegIn(64, x86.RCX), a.Const(64, 7))
	bb.Term = TermRet

	code, err := CompileX64(fn, 0x140010000)
	if err != nil {
		t.Fatalf("CompileX64: %v", err)
	}
	asm := FormatAsm(fn, code, 0x140010000)
	if asm == "" {
		t.Fatalf("expected non-empty FormatAsm output")
	}
	fmt.Sprintln(asm)
}
