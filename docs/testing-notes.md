# How tests fail silently in this repository

Every test in this project passed when it was written. Eight of them proved nothing, and
each took a mutation run to discover — breaking the code and watching which tests *didn't*
fail. They are collected here because every one of them will recur, and because reading a
test is not how you find them.

The standard this repository holds: **a guard is tested when you have deleted it and
watched a named test fail.** A green suite is not evidence. Run mutations with an anchored
string replacement asserted to match exactly once (a naive `str.replace` takes the first
occurrence, possibly in another function, and reports a false pass), never with a bare
`sed -i` (macOS needs a suffix argument and silently mutates nothing without one), and
with `pytest` run *without* `-x` so you see the whole kill set.

A count of mutants you chose is a count, not a mutation score. The set is chosen by
whoever wrote the code and inherits the same blind spots: one task here reported 70 of 70
killed, and an independent set of 30 found five survivors, two of them guards the author
believed it had mutated.

## The eight shapes

1. **A guard masked by its neighbour.** Deleting a check killed no test, because an
   earlier check raised first on the same fixture. From the test output this is
   indistinguishable from a weak assertion. Build each guard's fixture so only that guard
   can be the cause of the raise.

2. **Expected and actual coinciding in the fixture.** An assertion that a value equals the
   right thing passes just as well when swapped for a wrong thing that happens to be equal
   there. Make the fixture's values genuinely distinct in every field you assert on.

3. **A constant equal to the real value.** Hard-coding a version string survived every
   assertion made against package metadata, because the constant matched. Pin such a value
   by monkeypatching its source and asserting the record follows.

4. **A test that could never fail.** The import-weight test listed `httpx` — a package
   this project does not install, and never did; the real dependency is `httpx2`. It
   asserted the absence of something that could not have been present. When a test checks
   that something is *not* there, check that it fails when it is.

5. **Candidate implementations agreeing on the tested inputs.** Exponential backoff
   `0.5·2^(n-1)` and linear `0.5·n` are equal for the first two attempts. Two retries
   could not tell them apart; three can.

6. **A fixture knob never varied.** `FakeServer.fail_status` was declared, stored and
   read, and no test ever passed it — so every 5xx test ran at 503 and the 500 boundary
   was invisible. When reviewing a test helper, check which of its parameters any test
   actually sets.

7. **A sole oracle living in the fixture.** Three behaviours were asserted only inside a
   hand-written stub. The mutants killed 25 tests each with the stub intact and **zero**
   once one stub line was loosened — coverage that looked broad and was one fixture line.
   Worse than an untested behaviour, because the count says the opposite. Ask of each
   behaviour: which test *names* it?

8. **A positional gather exercised only on a prefix.** `values[selected]` and
   `values[:n]` are identical whenever the selected indices are a contiguous prefix, and
   fixtures put their skipped items last by habit. Every test of a selection needs at
   least one skipped item *before* a kept one.

## Two habits that found most of them

**Prefer a real library to a stub.** Installing the real `anndata` in the dev environment
immediately surfaced two defects a stub had hidden, including one in the test's own
expectation. Where a dependency is cheap to install, install it; shape 7 only exists
because `torch` and `transformers` are not.

**Prefer an independent oracle to a restatement.** The strongest tests here reimplement
the reference behaviour rather than asserting the implementation's own output back at it:
`_card_parse_genes` and `_card_feature_rows` in `tests/test_parse.py`, and `_card_transform`
in `tests/test_expression_decoder.py`. A test that computes the expected value the same
way the code does is a tautology with extra steps.
