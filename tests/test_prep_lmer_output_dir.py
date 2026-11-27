# test_prep_lmer_output_dir.py
#
# scripts/prep_lmer_data.py must create the output file's parent directory: the
# translated-instructions prep-lmer leaves write to
# postprocessed-results-global-piqa-nonparallel-translated-instructions/, which does
# not exist until the first leaf runs. Creating an existing directory must stay a no-op.
import json


def _run(tmp_path, out):
    import prep_lmer_data

    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"id": "x", "correct": True, "content": "The best answer is: A"}) + "\n")
    prep_lmer_data.main(str(inp), str(out), "m", "cond", "sw", False, None, None, None, None, None,
                        None, None, False, False)


def test_creates_a_missing_output_directory(tmp_path):
    out = tmp_path / "does" / "not" / "exist" / "out.jsonl"

    _run(tmp_path, out)

    assert json.loads(out.read_text().splitlines()[0])["correct"] is True


def test_an_existing_output_directory_still_works(tmp_path):
    out = tmp_path / "out.jsonl"

    _run(tmp_path, out)

    assert out.exists()
