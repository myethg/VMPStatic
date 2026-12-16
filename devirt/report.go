package devirt

import (
	"fmt"
	"sort"
	"strings"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

// FormatReport produces a human-readable lifted VMIL & simplified pseudo-assembly
// dump for all lifted functions, resolving IAT call targets via img.Imports.
func FormatReport(funcs []*IRFunc, img *pe.Image) string {
	var sb strings.Builder
	iatMap := buildIATMap(img)

	completeCnt := 0
	partialCnt := 0
	totalHandlers := 0
	totalLUTs := 0
	for _, fn := range funcs {
		if fn == nil {
			continue
		}
		if fn.Complete {
			completeCnt++
		} else {
			partialCnt++
		}
		totalHandlers += fn.HandlerCount
		totalLUTs += fn.LUTSynthCount
	}

	sb.WriteString("================================================================================\n")
	sb.WriteString("VMPStatic Devirtualizer Report (VMIL SSA IR)\n")
	if img != nil {
		arch := "x86 (PE32)"
		if img.Is64 {
			arch = "x64 (PE32+)"
		}
		fmt.Fprintf(&sb, "Target Arch   : %s | ImageBase: 0x%x | EntryPoint RVA: 0x%x\n",
			arch, img.ImageBase, img.EntryPoint)
	}
	fmt.Fprintf(&sb, "Functions     : %d total (%d complete, %d partial) | Handlers: %d | LUTs Synthesized: %d\n",
		len(funcs), completeCnt, partialCnt, totalHandlers, totalLUTs)
	sb.WriteString("================================================================================\n\n")

	for i, fn := range funcs {
		if fn == nil {
			continue
		}
		formatFuncReport(&sb, fn, img, iatMap)
		if i+1 < len(funcs) {
			sb.WriteByte('\n')
		}
	}
	return sb.String()
}

// FormatAsm disassembles recompiled native machine code for fn starting at baseVA,
// pairing a compact header with clean x86/x64 disassembly and hex bytes.
func FormatAsm(fn *IRFunc, code []byte, baseVA uint64) string {
	var sb strings.Builder
	is64 := true
	if fn != nil {
		is64 = fn.Is64
		status := "COMPLETE"
		if !fn.Complete {
			status = "PARTIAL"
		}
		fmt.Fprintf(&sb, "; function sub_%x [%s] %s (%d bytes @ 0x%x)\n",
			fn.EntryRVA, fn.Kind.String(), status, len(code), baseVA)
	} else {
		fmt.Fprintf(&sb, "; recompiled code (%d bytes @ 0x%x)\n", len(code), baseVA)
	}

	off := 0
	for off < len(code) {
		va := baseVA + uint64(off)
		ins := x86.Decode(code[off:], is64)
		instLen := int(ins.Len)
		if ins.Op == x86.OpInvalid || instLen <= 0 || off+instLen > len(code) {
			fmt.Fprintf(&sb, "  0x%08x:  %02x                      db 0x%02x\n",
				va, code[off], code[off])
			off++
			continue
		}

		var hexBuf strings.Builder
		for j := 0; j < instLen; j++ {
			if j > 0 {
				hexBuf.WriteByte(' ')
			}
			fmt.Fprintf(&hexBuf, "%02x", code[off+j])
		}
		hexStr := hexBuf.String()
		if len(hexStr) < 23 {
			hexStr += strings.Repeat(" ", 23-len(hexStr))
		}
		fmt.Fprintf(&sb, "  0x%08x:  %s %s\n", va, hexStr, ins.String(va))
		off += instLen
	}
	return sb.String()
}

func buildIATMap(img *pe.Image) map[uint64]string {
	m := make(map[uint64]string)
	if img == nil {
		return m
	}
	imports := img.Imports
	if len(imports) == 0 {
		imports = img.ParseImports()
	}
	for _, imp := range imports {
		if imp.IATRVA == 0 {
			continue
		}
		va := img.ImageBase + uint64(imp.IATRVA)
		var label string
		if imp.ByOrdinal {
			label = fmt.Sprintf("%s!#%d", imp.DLL, imp.Ordinal)
		} else {
			label = fmt.Sprintf("%s!%s", imp.DLL, imp.Name)
		}
		m[va] = label
	}
	return m
}

func formatFuncReport(sb *strings.Builder, fn *IRFunc, img *pe.Image, iatMap map[uint64]string) {
	va := uint64(fn.EntryRVA)
	if img != nil {
		va = img.ImageBase + uint64(fn.EntryRVA)
	}
	arch := "x86"
	if fn.Is64 {
		arch = "x64"
	}
	status := "COMPLETE"
	if !fn.Complete {
		status = "PARTIAL"
	}

	fmt.Fprintf(sb, "--------------------------------------------------------------------------------\n")
	fmt.Fprintf(sb, "FUNC sub_%x (RVA 0x%x, VA 0x%x) [%s] [%s] status=%s\n",
		va, fn.EntryRVA, va, fn.Kind.String(), arch, status)
	fmt.Fprintf(sb, "  blocks=%d | handlers=%d | lut_synth=%d\n",
		len(fn.Blocks), fn.HandlerCount, fn.LUTSynthCount)
	if fn.Diag != "" {
		fmt.Fprintf(sb, "  diag: %s\n", fn.Diag)
	}

	if len(fn.Blocks) == 0 {
		sb.WriteString("  <no blocks lifted>\n")
		return
	}

	// Build predecessor map for clearer CFG annotations.
	preds := make([][]int, len(fn.Blocks))
	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		for _, succ := range bb.Successors() {
			if succ >= 0 && succ < len(preds) {
				preds[succ] = append(preds[succ], bb.ID)
			}
		}
	}
	for i := range preds {
		sort.Ints(preds[i])
	}

	wb := fn.WordBits()
	numRegs := fn.NumRegs()

	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		sb.WriteByte('\n')
		if bb.KeyVIP != 0 {
			fmt.Fprintf(sb, "  BB%d (key=0x%x)", bb.ID, bb.KeyVIP)
		} else {
			fmt.Fprintf(sb, "  BB%d", bb.ID)
		}
		if len(preds[bb.ID]) > 0 {
			sb.WriteString("  ; preds: ")
			for k, p := range preds[bb.ID] {
				if k > 0 {
					sb.WriteString(", ")
				}
				fmt.Fprintf(sb, "BB%d", p)
			}
		}
		sb.WriteString(":\n")

		// Statements in execution order.
		callIdx := 0
		for _, st := range bb.Stmts {
			switch st.Kind {
			case StmtAssign:
				w := st.Width
				if w == 0 {
					w = wb
				}
				if st.DstSlot >= 0 {
					fmt.Fprintf(sb, "    t%d.%d = %s\n", st.DstSlot, w, fmtExpr(fn.Arena, st.Val))
				} else {
					fmt.Fprintf(sb, "    %s = %s\n", RegName(st.DstReg, w), fmtExpr(fn.Arena, st.Val))
				}
			case StmtStore:
				w := st.Width
				if w == 0 {
					w = wb
				}
				segPrefix := ""
				if sn := SegName(st.Seg); sn != "" {
					segPrefix = sn + ":"
				}
				fmt.Fprintf(sb, "    mem%d[%s%s] = %s\n", w, segPrefix, fmtExpr(fn.Arena, st.Addr), fmtExpr(fn.Arena, st.Val))
			case StmtCall:
				targetStr := formatCallTarget(st, fn.Arena, img, iatMap)
				fmt.Fprintf(sb, "    call #%d %s\n", callIdx, targetStr)
				callIdx++
			}
		}

		// Outgoing live register transfers.
		for r := 0; r < numRegs; r++ {
			id := bb.OutRegs[r]
			if id == ExprInvalid {
				continue
			}
			// Skip identity pass-through if unoptimized.
			if fn.Arena != nil {
				e := fn.Arena.Get(id)
				if e.Op == ERegIn && e.Aux == uint8(r) && e.Width == wb {
					continue
				}
			}
			fmt.Fprintf(sb, "    out.%s = %s\n", RegName(uint8(r), wb), fmtExpr(fn.Arena, id))
		}

		// Terminator.
		switch bb.Term {
		case TermJmp:
			fmt.Fprintf(sb, "    jmp BB%d\n", bb.TrueBB)
		case TermBr:
			fmt.Fprintf(sb, "    br (%s) ? BB%d : BB%d\n", fmtExpr(fn.Arena, bb.Cond), bb.TrueBB, bb.FalseBB)
		case TermRet:
			retReg := RegName(x86.RAX, wb)
			retExpr := bb.OutRegs[x86.RAX]
			if bb.StackPop > 0 {
				if retExpr != ExprInvalid {
					fmt.Fprintf(sb, "    ret 0x%x  ; %s = %s\n", bb.StackPop, retReg, fmtExpr(fn.Arena, retExpr))
				} else {
					fmt.Fprintf(sb, "    ret 0x%x\n", bb.StackPop)
				}
			} else {
				if retExpr != ExprInvalid {
					fmt.Fprintf(sb, "    ret       ; %s = %s\n", retReg, fmtExpr(fn.Arena, retExpr))
				} else {
					sb.WriteString("    ret\n")
				}
			}
		case TermIndirect:
			if bb.Cond != ExprInvalid {
				fmt.Fprintf(sb, "    jmp_indirect %s\n", fmtExpr(fn.Arena, bb.Cond))
			} else {
				sb.WriteString("    jmp_indirect <unresolved>\n")
			}
		}
	}
}

func formatCallTarget(st IRStmt, arena *ExprArena, img *pe.Image, iatMap map[uint64]string) string {
	if st.TargetVA != 0 {
		if api, ok := iatMap[st.TargetVA]; ok {
			return fmt.Sprintf("0x%x <%s>", st.TargetVA, api)
		}
		if img != nil && img.InImage(st.TargetVA) {
			rva := uint32(st.TargetVA - img.ImageBase)
			return fmt.Sprintf("0x%x <sub_%x>", st.TargetVA, rva)
		}
		return fmt.Sprintf("0x%x", st.TargetVA)
	}
	if st.Addr != ExprInvalid {
		if arena != nil {
			ae := arena.Get(st.Addr)
			if ae.Op == EConst {
				if api, ok := iatMap[ae.Imm]; ok {
					return fmt.Sprintf("[0x%x] <%s>", ae.Imm, api)
				}
				return fmt.Sprintf("[0x%x]", ae.Imm)
			}
		}
		return fmt.Sprintf("[%s]", fmtExpr(arena, st.Addr))
	}
	if st.Val != ExprInvalid {
		return fmtExpr(arena, st.Val)
	}
	return "<unknown>"
}

func fmtExpr(arena *ExprArena, id ExprID) string {
	if id == ExprInvalid {
		return "<invalid>"
	}
	if arena == nil {
		return fmt.Sprintf("e#%d", id)
	}
	return arena.Format(id)
}
