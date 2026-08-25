# Round-3 reward-engine environment — source this in EVERY r3 launch shell
# (single-turn AND multi-turn, training AND eval) so both lineages score
# against the same MLIP:
#
#   source scripts/r3_reward_env.sh
#
# The matched-pair comparison (qwen35_st_honest_r3 vs qwen35_mt_honest_r3) is
# only valid if the reward engine is identical. build_reward_engine enforces
# what it can: a server on the URL serving a different model fails the
# launch, and EXPECT_BACKEND set without a URL fails instead of silently
# falling back to local CHGNet. What it cannot catch is one launch sourcing
# this file and the other exporting nothing at all — so source it everywhere.
#
# Prereq: the equflashv2 server must be up (bash scripts/run_mlip_servers.sh
# --train-only), else env construction fails fast at launch — by design.

# MATRL_MLIP_PORT overrides the port ONLY — the backend is still pinned to
# equflashv2, so a shard pointed at the wrong server still fails the launch.
# Used when several equflashv2 replicas are up (one per GPU, one port each) to
# fan an eval grid out across them; leave unset for the canonical single
# training reward server on 8300.
# Honor pre-set URLs so a caller can point at MULTIPLE relax replicas
# (RemoteMLIPEvaluator takes a comma-separated list and drains one shared queue
# through all of them). Defaults are unchanged when nothing is exported.
export MATRL_MLIP_SCORE_URL=${MATRL_MLIP_SCORE_URL:-http://127.0.0.1:${MATRL_MLIP_PORT:-8300}/score}
export MATRL_MLIP_RELAX_URL=${MATRL_MLIP_RELAX_URL:-http://127.0.0.1:${MATRL_MLIP_PORT:-8300}/relax}
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
