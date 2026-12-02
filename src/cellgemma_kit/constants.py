"""Facts about one checkpoint. Changing DEFAULT_REVISION means regenerating the goldens."""

DEFAULT_REPO = "google/cellgemma-e4b"
DEFAULT_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
# Pasted literal, deliberately not computed at import: the test recomputes it.
PREAMBLE_SHA256 = "193d290ba02944290676631880666bfeffee7e72fe67170efc145a5e7c151ec9"

TOP_K = 1000
CONTEXT_TOKENS = 16384

# Gemma 4 turn wrapper: TURN_PREFIX + body + TURN_SUFFIX.
TURN_PREFIX = "<bos><|turn>user\n"
TURN_SUFFIX = "<turn|>\n<|turn>model\n"

# One-hot over the eight training tasks; this library always uses the last
# slot (the mean_global residual task).
TASK_MEAN_GLOBAL_RESIDUAL: tuple[float, ...] = (0.0,) * 7 + (1.0,)
