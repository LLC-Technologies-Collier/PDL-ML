#!/usr/bin/env bash
# Benchmark C++ TensorRT Edge-LLM llm_inference per prompt (Q1..Q4) AND aggregate,
# ensuring exact prompt_tokens, TTFT, prefill tok/s, decode tok/s, and ITL.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash bench_edgellm_cpp.sh <llm_inference_bin> <engine_dir> <label> [warmup=2]" >&2
  exit 1
fi

BIN="$1"
ENGINE_DIR="$2"
LABEL="$3"
WARMUP="${4:-2}"
WORK="$(mktemp -d /tmp/edgellm-cpp-bench.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

BYTES="$(stat -c%s "$ENGINE_DIR/llm.engine" 2>/dev/null || echo 0)"

PROMPTS=(
  "What was the name of the 44th president of the United States?"
  "What is the capital of Japan?"
  "Why is the sky blue?"
  "What is 17 * 23?"
)
QIDS=(Q1 Q2 Q3 Q4)

for i in 0 1 2 3; do
  qid="${QIDS[$i]}"
  prompt="${PROMPTS[$i]}"
  cat > "$WORK/$qid.json" <<EOF
{
  "requests": [{"messages": [{"role": "user", "content": "$prompt"}]}],
  "top_p": 1,
  "temperature": 0,
  "apply_chat_template": true,
  "batch_size": 1,
  "top_k": 1,
  "max_generate_length": 32,
  "enable_thinking": false
}
EOF
  "$BIN" \
    --engine-dir="$ENGINE_DIR" \
    --input-file="$WORK/$qid.json" \
    --output-file="$WORK/$qid-out.json" \
    --dump-profile \
    --warmup="$WARMUP" > "$WORK/$qid.log" 2>&1
done

perl -MJSON::PP=decode_json -e '
  use strict; use warnings;
  my ($work, $label, $bytes) = @ARGV;
  my (@ptoks, @ttfts, @pres, @decs, @itls, @walls);
  for my $qid (qw(Q1 Q2 Q3 Q4)) {
    open my $fh, "<", "$work/$qid.log" or die $!;
    local $/;
    my $log = <$fh>;
    close $fh;
    my ($ptok) = $log =~ /=== LLM Prefill ===.*?Computed Tokens:\s*(\d+)/s;
    my ($ttft) = $log =~ /=== LLM Prefill ===.*?Average Time per Run:\s*([0-9.]+)\s*ms/s;
    my ($pre)  = $log =~ /=== LLM Prefill ===.*?Tokens\/Second:\s*([0-9.]+)/s;
    my ($gen)  = $log =~ /=== LLM Generation.*?Generated Tokens:\s*(\d+)/s;
    my ($dec)  = $log =~ /=== LLM Generation.*?Tokens\/Second:\s*([0-9.]+)/s;
    my ($itl)  = $log =~ /=== LLM Generation.*?Average Time per Token:\s*([0-9.]+)\s*ms/s;
    my ($wall) = $log =~ /Wall-Clock Tokens\/Second:\s*([0-9.]+)/;
    $ptok //= 0; $ttft //= 0; $pre //= 0; $gen //= 0; $dec //= 0; $itl //= 0; $wall //= 0;
    printf "CPP_%s_%s: ptok=%d ttft=%.1fms prefill=%.1ftok/s gen=%d decode=%.2ftok/s itl=%.2fms wall=%.2ftok/s\n",
      $label, $qid, $ptok, $ttft, $pre, $gen, $dec, $itl, $wall;
    push @ptoks, $ptok; push @ttfts, $ttft; push @pres, $pre;
    push @decs, $dec;   push @itls, $itl;   push @walls, $wall;
  }
  my $sp = 0; $sp += $_ for @ptoks;
  my $st = 0; $st += $_ for @ttfts;
  my $ap = $st > 0 ? ($sp / ($st / 1000.0)) : 0;
  my $md = 0; $md += $_ for @decs; $md /= 4;
  my $mi = 0; $mi += $_ for @itls; $mi /= 4;
  my $mw = 0; $mw += $_ for @walls; $mw /= 4;
  printf "CPP_SUMMARY_%s: bytes=%d ptok=%s | ttft=%s | prefill=%s | agg_prefill=%.1f | decode=%s | mean_decode=%.2f | mean_itl=%.2f | mean_wall=%.2f\n",
    $label, $bytes,
    join("/", @ptoks),
    join(" / ", map { sprintf("%.1f", $_) } @ttfts),
    join(" / ", map { sprintf("%.1f", $_) } @pres),
    $ap,
    join(" / ", map { sprintf("%.2f", $_) } @decs),
    $md, $mi, $mw;
' "$WORK" "$LABEL" "$BYTES"
