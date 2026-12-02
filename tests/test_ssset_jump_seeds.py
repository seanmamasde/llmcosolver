from llmcosolver.ssset.eval.jump_seeds import build


def test_site_records_rebuild_theorems_flag_stale_entries_and_seed_from_smaller_sets(tmp_path):
    (tmp_path / "DATABASE.TXT").write_text(
        "a(7)<=13 1 2 4 5 10 11 13 (fixture)\r\n"
        "m(2)<=3 1 2 (fixture)\n"
        "a(9)<=20 1 2 6 7 9 14 15 18 20 (Known when the website was started)\n")
    (tmp_path / "BEST.TXT").write_text("7 13 Search\n8 14 Theorem 2\n9 21 Search\n")
    pools = build(tmp_path, range(8, 10))["pools"]
    assert set(pools) == {"14", "20"}
    # Theorem 2 with residues {1,2} mod 3 and q-set {1,2,4,5} gives the a(8)=14 record.
    assert pools["14"]["record"]["witness"] == [1, 2, 4, 5, 10, 11, 13, 14]
    assert pools["14"]["sets"] == [[1, 2, 4, 5, 10, 11, 13]] and pools["14"]["target_size"] == 8
    assert not pools["14"]["record"]["stale_best_txt"]
    # The 9-record is seeded by the rebuilt 8-set, not by a deletion of the 9-witness.
    assert pools["20"]["sets"] == [[1, 2, 4, 5, 10, 11, 13, 14]] and pools["20"]["source_n"] == 14
    assert pools["20"]["record"]["stale_best_txt"]
