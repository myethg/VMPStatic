package unpack

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"io"
	"strings"

	"github.com/notsnakesilent/VMPStatic/pe"
)

// EmbeddedPayload represents a VMProtect-protected PE (.exe/.dll/.bin) discovered
// inside a PyInstaller CArchive bundle.
type EmbeddedPayload struct {
	Name    string
	Data    []byte
	VMPInfo pe.VMPSectionInfo
}

var pyInstallerMagic = []byte{'M', 'E', 'I', 0x0C, 0x0B, 0x0A, 0x0B, 0x0E}

// ExtractPyInstallerVMPPayloads statically detects whether raw is a PyInstaller
// executable (trailing MEI CArchive cookie) and extracts any embedded PE32/PE32+
// payloads that appear to be VMProtect-protected (ignoring standard Python runtime DLLs).
// Returns (isPyInstaller, payloads). Never executes any code.
func ExtractPyInstallerVMPPayloads(raw []byte) (bool, []EmbeddedPayload) {
	if len(raw) < 128 {
		return false, nil
	}
	// Search the trailing 4 KB for the PyInstaller MEI cookie.
	searchLo := len(raw) - 4096
	if searchLo < 0 {
		searchLo = 0
	}
	rel := bytes.LastIndex(raw[searchLo:], pyInstallerMagic)
	if rel < 0 {
		return false, nil
	}
	cookieOff := searchLo + rel
	if cookieOff+24 > len(raw) {
		return false, nil
	}

	pkgLen := int(int32(binary.BigEndian.Uint32(raw[cookieOff+8 : cookieOff+12])))
	tocOff := int(int32(binary.BigEndian.Uint32(raw[cookieOff+12 : cookieOff+16])))
	tocLen := int(int32(binary.BigEndian.Uint32(raw[cookieOff+16 : cookieOff+20])))
	if pkgLen <= 0 || tocOff < 0 || tocLen <= 0 || tocOff+tocLen > pkgLen {
		return true, nil
	}

	// PyInstaller 2.1+ uses an 88-byte cookie; older versions use 24 bytes.
	pkgStart := (cookieOff + 88) - pkgLen
	if cookieOff+88 > len(raw) || pkgStart < 0 {
		pkgStart = (cookieOff + 24) - pkgLen
	}
	if pkgStart < 0 || pkgStart+tocOff+tocLen > len(raw) {
		return true, nil
	}

	pos := pkgStart + tocOff
	end := pos + tocLen
	var payloads []EmbeddedPayload
	for pos+18 <= end {
		esize := int(int32(binary.BigEndian.Uint32(raw[pos : pos+4])))
		dpos := int(int32(binary.BigEndian.Uint32(raw[pos+4 : pos+8])))
		dlen := int(int32(binary.BigEndian.Uint32(raw[pos+8 : pos+12])))
		ulen := int(int32(binary.BigEndian.Uint32(raw[pos+12 : pos+16])))
		cflag := raw[pos+16]
		tcode := raw[pos+17]
		if esize < 18 || pos+esize > end {
			break
		}
		name := strings.TrimRight(string(raw[pos+18:pos+esize]), "\x00")
		pos += esize

		// Skip small entries, Python scripts/PYZ, and standard Python runtime binaries.
		if tcode == 'z' || tcode == 's' || ulen < 64*1024 || dpos < 0 || dlen <= 0 || pkgStart+dpos+dlen > len(raw) {
			continue
		}
		low := strings.ToLower(name)
		if strings.HasPrefix(low, "python") || strings.HasPrefix(low, "vcruntime") ||
			strings.HasPrefix(low, "ucrtbase") || strings.HasPrefix(low, "api-ms-win-") ||
			strings.HasSuffix(low, ".pyd") || strings.HasSuffix(low, ".py") {
			continue
		}
		if !strings.HasSuffix(low, ".exe") && !strings.HasSuffix(low, ".dll") &&
			!strings.HasSuffix(low, ".sys") && !strings.HasSuffix(low, ".bin") {
			continue
		}

		chunk := raw[pkgStart+dpos : pkgStart+dpos+dlen]
		var data []byte
		if cflag != 0 {
			zr, err := zlib.NewReader(bytes.NewReader(chunk))
			if err != nil {
				continue
			}
			dec, err := io.ReadAll(io.LimitReader(zr, int64(ulen)+65536))
			zr.Close()
			if err != nil {
				continue
			}
			data = dec
		} else {
			data = chunk
		}

		if len(data) < 0x200 || data[0] != 'M' || data[1] != 'Z' {
			continue
		}
		img, err := pe.Parse(data)
		if err != nil {
			continue
		}
		vmpInfo := img.ClassifyVMP()
		if len(vmpInfo.VMPIndices) == 0 && !vmpInfo.HasPacker && !vmpInfo.HasImportProt {
			continue
		}
		payloads = append(payloads, EmbeddedPayload{
			Name:    name,
			Data:    data,
			VMPInfo: vmpInfo,
		})
	}
	return true, payloads
}
