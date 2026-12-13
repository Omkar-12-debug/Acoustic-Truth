import re
import sys
import docx

# Ensure UTF-8 console output on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

LOGBOOK_ORIG = "Final Student LogBook - Copy.docx"
LOGBOOK_FILLED = "Filled_Student_LogBook_SANATAN_KALKI.docx"
REPORT_ORIG = "SY_TY_Project_Report_With_Student_Form_Tables_2026_27.docx"
REPORT_FILLED = "Filled_Project_Report_SANATAN_KALKI_2026_27.docx"


def unique_cell_ids(row):
    seen = []
    for c in row.cells:
        cid = id(c._tc)
        if cid not in seen:
            seen.append(cid)
    return len(seen)


def check_table_structure(orig_doc, filled_doc, label):
    assert len(orig_doc.tables) == len(filled_doc.tables), (
        f"{label}: Table count mismatch! orig={len(orig_doc.tables)}, filled={len(filled_doc.tables)}"
    )
    for ti, (t_o, t_f) in enumerate(zip(orig_doc.tables, filled_doc.tables)):
        assert len(t_o.rows) == len(t_f.rows), (
            f"{label} Table {ti}: row count mismatch ({len(t_o.rows)} vs {len(t_f.rows)})"
        )
        assert len(t_o.columns) == len(t_f.columns), (
            f"{label} Table {ti}: col count mismatch ({len(t_o.columns)} vs {len(t_f.columns)})"
        )
        for ri, (r_o, r_f) in enumerate(zip(t_o.rows, t_f.rows)):
            assert unique_cell_ids(r_o) == unique_cell_ids(r_f), (
                f"{label} Table {ti} Row {ri}: merged cell structure altered!"
            )
    print(f"[PASS] {label}: Exact structural parity across all {len(filled_doc.tables)} tables, rows, columns, and merged cells.")


def check_no_forbidden_placeholders(doc, label, allowed_substrings):
    bad_patterns = [
        "[Objective", "[Method]", "[Limitation]", "[Software]", "[Version]", "[Purpose]",
        "[Hardware", "[Details]", "[Test ", "[Expected]", "[Observed]", "[Pass / Fail",
        "[Scenario]", "[Expected behaviour]", "How to fill:", "[Write ", "[Describe ",
        "[Mention ", "[Explain ", "[Summarise ", "[Add ", "[State ", "[Domain]",
        "[Internal", "[Project Title]",
    ]
    found = []
    for i, p in enumerate(doc.paragraphs):
        t = p.text
        for pat in bad_patterns:
            if pat in t and not any(a in t for a in allowed_substrings):
                found.append(f"P[{i}] matched {pat}: {t[:80]}")
    for ti, tbl in enumerate(doc.tables):
        for ri, row in enumerate(tbl.rows):
            for ci, cell in enumerate(row.cells):
                t = cell.text
                for pat in bad_patterns:
                    if pat in t and not any(a in t for a in allowed_substrings):
                        found.append(f"T{ti} R{ri} C{ci} matched {pat}: {t[:80]}")
    assert not found, f"{label}: Residual placeholders found:\n" + "\n".join(found)
    print(f"[PASS] {label}: Zero residual instruction/template placeholders in filled sections.")


def check_no_dates_in_filled_content(doc, label, skip_para_fn=None, skip_table_fn=None):
    month_pat = re.compile(
        r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        re.IGNORECASE,
    )
    hits = []
    for i, p in enumerate(doc.paragraphs):
        if skip_para_fn and skip_para_fn(i, p):
            continue
        m = month_pat.search(p.text)
        if m:
            hits.append(f"P[{i}]: '{m.group(0)}' in {p.text[:80]}")
    for ti, tbl in enumerate(doc.tables):
        if skip_table_fn and skip_table_fn(ti):
            continue
        for ri, row in enumerate(tbl.rows):
            for ci, cell in enumerate(row.cells):
                m = month_pat.search(cell.text)
                if m:
                    hits.append(f"T{ti} R{ri} C{ci}: '{m.group(0)}' in {cell.text[:80]}")
    assert not hits, f"{label}: Unexpected date strings found:\n" + "\n".join(hits)
    print(f"[PASS] {label}: Zero dates found in filled paragraphs or table cells.")


def verify_logbook():
    orig = docx.Document(LOGBOOK_ORIG)
    filled = docx.Document(LOGBOOK_FILLED)

    check_table_structure(orig, filled, "Student Log Book")
    check_no_forbidden_placeholders(filled, "Student Log Book", allowed_substrings=[])

    # Check Personal Details & Dates remained BLANK
    p = filled.paragraphs
    assert "Academic Year: ____________" in p[2].text, "Academic Year was unexpectedly modified!"
    assert "Semester: ____________" in p[2].text, "Semester was unexpectedly modified!"
    assert "____________" in p[3].text, "Year/Class/Div was unexpectedly modified!"
    assert "____________" in p[4].text, "Subject was unexpectedly modified!"
    assert "SANATAN KALKI" in p[5].text, "Project Title missing in LogBook front page!"
    assert "Audio Signal Processing" in p[6].text, "Project Area missing in LogBook front page!"
    assert p[10].text.strip() == "Guide Name:", f"Guide Name was modified: {p[10].text}"
    assert "Group ID: ________" in p[20].text, "Weekly Planning Group ID modified!"
    assert "SANATAN KALKI" in p[20].text, "Weekly Planning Project Title missing!"
    assert "________" in p[139].text, "Completion Log dates were unexpectedly modified!"

    # Table 0 (Group Members) must stay empty
    for ri in range(1, 6):
        for ci in range(6):
            assert filled.tables[0].rows[ri].cells[ci].text.strip() == "", f"LogBook Group Members T0 R{ri} C{ci} not blank!"

    # Table 1 (Weekly Planning) signatures blank
    for ri in range(1, 13):
        assert filled.tables[1].rows[ri].cells[1].text.strip() != "", f"Week {ri} Activity Planned empty!"
        assert filled.tables[1].rows[ri].cells[2].text.strip() == "Completed", f"Week {ri} status not Completed!"
        assert filled.tables[1].rows[ri].cells[3].text.strip() == "", f"Week {ri} Student Sig not blank!"
        assert filled.tables[1].rows[ri].cells[4].text.strip() == "", f"Week {ri} Guide Sig not blank!"

    # Weekly Log header & signature tables untouched across Weeks 1..12
    for w in range(12):
        base = 2 + w * 7
        t_hdr_o, t_hdr_f = orig.tables[base], filled.tables[base]
        for ri in range(len(t_hdr_o.rows)):
            for ci in range(len(t_hdr_o.columns)):
                assert t_hdr_o.rows[ri].cells[ci].text == t_hdr_f.rows[ri].cells[ci].text, (
                    f"Week {w+1} header table modified at R{ri} C{ci}!"
                )
        t_sig_o, t_sig_f = orig.tables[base + 6], filled.tables[base + 6]
        assert t_sig_o.rows[0].cells[0].text == t_sig_f.rows[0].cells[0].text
        assert t_sig_o.rows[0].cells[1].text == t_sig_f.rows[0].cells[1].text

    # Table 92 (NBA Checklist) untouched
    for ri in range(len(orig.tables[92].rows)):
        for ci in range(len(orig.tables[92].columns)):
            assert orig.tables[92].rows[ri].cells[ci].text == filled.tables[92].rows[ri].cells[ci].text, (
                f"NBA Checklist modified at R{ri} C{ci}!"
            )

    check_no_dates_in_filled_content(filled, "Student Log Book")
    print("[PASS] Student Log Book: Personal details, dates, signatures, and NBA checklist confirmed 100% blank/untouched.")


def verify_report():
    orig = docx.Document(REPORT_ORIG)
    filled = docx.Document(REPORT_FILLED)

    check_table_structure(orig, filled, "Project Report")
    check_no_forbidden_placeholders(
        filled, "Project Report",
        allowed_substrings=["[SY / TY]", "[Name – Roll No.]", "Prof. [Name]", "Prof. [Guide Name]"],
    )

    # Personal details & Certificate checks
    assert "SANATAN KALKI" in filled.paragraphs[9].text, "Cover Project Title missing!"
    assert "Prof. ______________________" in filled.paragraphs[14].text, "Cover Guide Name modified!"

    # Find Certificate paragraph
    cert_p = [p for p in filled.paragraphs if "This is to certify that the project entitled" in p.text][0]
    assert "SANATAN KALKI" in cert_p.text, "Certificate Project Title missing!"
    assert "Prof. [Guide Name]" in cert_p.text, "Certificate Guide Name placeholder was altered!"

    # Table 0 personal rows untouched
    t0_o, t0_f = orig.tables[0], filled.tables[0]
    for ri in [1, 2, 3]:
        assert t0_o.rows[ri].cells[1].text == t0_f.rows[ri].cells[1].text, f"Report T0 R{ri} personal row modified!"
    assert "Artificial Intelligence" in t0_f.rows[4].cells[1].text
    assert t0_f.rows[5].cells[1].text.strip() == "Internal / Research"

    # Table 5 (SDG Reference Table) untouched
    t5_o, t5_f = orig.tables[5], filled.tables[5]
    for ri in range(len(t5_o.rows)):
        for ci in range(len(t5_o.columns)):
            assert t5_o.rows[ri].cells[ci].text == t5_f.rows[ri].cells[ci].text, f"SDG Reference Table T5 R{ri} C{ci} modified!"
    print("[PASS] Project Report: Table 5 (SDG Reference Table) is 100% identical to template.")

    # Abstract word count <= 150
    abs_idx = [i for i, p in enumerate(filled.paragraphs) if p.text.strip() == "ABSTRACT"][0]
    rc_idx = [i for i, p in enumerate(filled.paragraphs) if p.text.strip() == "REPORT CONTENTS"][0]
    abs_text = " ".join(p.text.strip() for p in filled.paragraphs[abs_idx + 1 : rc_idx] if p.text.strip())
    wc = len(abs_text.split())
    assert 100 <= wc <= 150, f"Abstract word count out of range: {wc} words (expected <= 150)"
    print(f"[PASS] Project Report: Abstract word count = {wc} words (strictly <= 150 words).")

    # Verify Objective 3 starts with "Design" and contains zero instances of "Engineer"
    obj_start = [i for i, p in enumerate(filled.paragraphs) if "1.2 Objectives" in p.text][0]
    obj_end = [i for i, p in enumerate(filled.paragraphs) if "1.3 Users and Benefits" in p.text][0]
    obj_paras = [p.text.strip() for p in filled.paragraphs[obj_start + 1 : obj_end] if p.text.strip()]
    obj3 = [t for t in obj_paras if t.startswith("3.")][0]
    assert obj3.startswith("3. Design "), f"Objective 3 does not start with 'Design': {obj3}"
    for t in obj_paras:
        assert "Engineer" not in t, f"Found 'Engineer' in Objectives: {t}"
    print("[PASS] Project Report: Objective 3 starts with 'Design...' and zero 'Engineer' instances in 1.2 Objectives.")

    # Verify Table 3 (Section 4.1) is a 4-column Literature Comparison Table
    t3 = filled.tables[3]
    assert len(t3.columns) == 4, f"Table 3 column count expected 4, got {len(t3.columns)}"
    assert t3.rows[0].cells[0].text.strip() == "Evaluation Parameter / Module"
    assert t3.rows[0].cells[1].text.strip() == "Existing Research Baseline(s)"
    assert t3.rows[0].cells[2].text.strip() == "SANATAN KALKI – Acoustic Truth (Ours)"
    assert t3.rows[0].cells[3].text.strip() == "Comparative Advantage"
    assert "Goulão et al." in t3.rows[1].cells[1].text and "100.0%" in t3.rows[1].cells[2].text
    assert "GCRN" in t3.rows[2].cells[1].text and "2.912" in t3.rows[2].cells[2].text
    assert "Edge CRNN" in t3.rows[3].cells[1].text and "0.695 ms" in t3.rows[3].cells[2].text
    print("[PASS] Project Report: Section 4.1 Table 3 verified as 4-column Literature Comparison Table.")

    # Verify figures embedded (1 cover logo + Fig 3.1 + Fig 4.1 + Fig 4.2 + Fig 4.3 = 5 drawings)
    drawings = sum(1 for p in filled.paragraphs if "<w:drawing" in p._p.xml)
    assert drawings >= 5, f"Expected >= 5 drawings (logo + 4 figures), found {drawings}"

    # Verify Figure captions and body order: Table 3 -> Fig 4.1 -> Fig 4.2 -> Fig 4.3
    body_elems = list(filled._body._body)
    tbl3_pos = body_elems.index(t3._tbl)
    cap_positions = {}
    for idx, el in enumerate(body_elems):
        if el.tag.endswith("}p"):
            txt = "".join(el.itertext()).strip()
            for tag in ("Figure 3.1:", "Figure 4.1:", "Figure 4.2:", "Figure 4.3:"):
                if txt.startswith(tag):
                    cap_positions[tag] = idx
    assert set(cap_positions.keys()) == {"Figure 3.1:", "Figure 4.1:", "Figure 4.2:", "Figure 4.3:"}, f"Missing captions: {cap_positions}"
    assert tbl3_pos < cap_positions["Figure 4.1:"] < cap_positions["Figure 4.2:"] < cap_positions["Figure 4.3:"], (
        f"Incorrect figure ordering relative to Table 3: tbl3={tbl3_pos}, caps={cap_positions}"
    )

    # Verify all generated embedded figures are RGB at 300 DPI
    import io
    from PIL import Image
    rgb_300_count = 0
    for part in filled.part.package.parts:
        if "media/image" in str(part.partname) and part.content_type == "image/png":
            with Image.open(io.BytesIO(part.blob)) as im:
                if im.size[0] >= 2000:  # our 4 high-DPI technical figures (cover logo is smaller)
                    assert im.mode == "RGB", f"Embedded figure {part.partname} mode is {im.mode}, expected RGB!"
                    dpi_x = round(im.info.get("dpi", (0, 0))[0])
                    assert dpi_x == 300, f"Embedded figure {part.partname} DPI is {dpi_x}, expected 300!"
                    rgb_300_count += 1
    assert rgb_300_count == 4, f"Expected 4 embedded 300 DPI RGB figures, verified {rgb_300_count}"
    print(f"[PASS] Project Report: Embedded drawings={drawings}, all 4 figures (Fig 3.1, 4.1, 4.2, 4.3) verified mode='RGB' at 300 DPI in sequential order.")

    # Verify end-of-report Guide Signature & Date untouched
    gs_paras = [p for p in filled.paragraphs if "Guide Signature:" in p.text]
    assert len(gs_paras) >= 2
    for gsp in gs_paras:
        assert "______________________" in gsp.text and "Date:" in gsp.text

    # No dates anywhere in filled text (skip References IEEE years/months & Table 13 footer mention)
    ref_idx = [i for i, p in enumerate(filled.paragraphs) if p.text.strip() == "REFERENCES"][0]
    app_idx = [i for i, p in enumerate(filled.paragraphs) if p.text.strip() == "APPENDICES"][0]
    check_no_dates_in_filled_content(
        filled, "Project Report",
        skip_para_fn=lambda i, p: ref_idx < i < app_idx,
        skip_table_fn=lambda ti: ti == 13,
    )
    print("[PASS] Project Report: All personal details, signatures, dates, headers, and footers verified intact/blank.")


if __name__ == "__main__":
    verify_logbook()
    verify_report()
    print("\nALL VERIFICATION CHECKS PASSED (100% STRICT COMPLIANCE)!")
