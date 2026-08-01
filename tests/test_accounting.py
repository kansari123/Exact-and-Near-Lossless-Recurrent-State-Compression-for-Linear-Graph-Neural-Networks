from gates import audited_ladder_counts


def test_ladder_accounting_legacy_and_v019_records_agree():
    legacy = {
        "basis_matvecs_registered": 10,
        "basis_matvecs_measured": 12,
        "r": 4,
        "cg_total_barred": 40,
        "rungs": [{"barred": True}, {"barred": True}],
    }
    current = {
        "accounting_version": "v0.19_corrected",
        "basis_matvecs_registered_legacy": 10,
        "basis_matvecs_measured": 12,
        "projection_matvecs": 4,
        "complete_setup_matvecs": 16,
        "cg_total_barred": 34,
        "cg_total_barred_corrected": 34,
        "cg_total_barred_registered_legacy": 40,
        "rungs": [{"barred": True}, {"barred": True}],
    }
    expected = {
        "serial_solves": 6,
        "registered_basis": 10,
        "registered_cg": 40,
        "corrected_cg": 34,
        "complete_setup": 16,
    }
    assert audited_ladder_counts(legacy, 3) == expected
    assert audited_ladder_counts(current, 3) == expected
