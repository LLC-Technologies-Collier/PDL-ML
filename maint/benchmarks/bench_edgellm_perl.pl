#!/usr/bin/env perl
use strict;
use warnings;
use Getopt::Long qw(GetOptions);
use JSON::PP qw(encode_json);
use Time::HiRes qw(time);
require PDL::ML::Engine::TensorRT::EdgeLLM;

my $engine_dir     = '';
my $label          = 'RUN';
my $max_new_tokens = 32;
my $warmup         = 2;
my $cuda_graph     = 1;
my $json_out       = '';
my $prompt_tok_csv = '';

GetOptions(
    'engine-dir=s'        => \$engine_dir,
    'label=s'             => \$label,
    'max-new-tokens=i'    => \$max_new_tokens,
    'warmup=i'            => \$warmup,
    'cuda-graph=i'        => \$cuda_graph,
    'json-out=s'          => \$json_out,
    'prompt-tokens-csv=s' => \$prompt_tok_csv,
) or die 'Usage: perl bench_edgellm_perl.pl --engine-dir DIR [--label NAME] [--max-new-tokens 32] [--warmup 2] [--cuda-graph 1] [--prompt-tokens-csv N1,N2,N3,N4] [--json-out FILE]' . "\n";

die '--engine-dir is required' . "\n" unless length $engine_dir;
my $engine_file  = $engine_dir . '/llm.engine';
my $engine_bytes = -f $engine_file ? (stat($engine_file))[7] : 0;

my @override_ptoks = length($prompt_tok_csv)
    ? map { int($_) } split(/,/x, $prompt_tok_csv)
    : ();

my $t_load = time();
my $llm = PDL::ML::Engine::TensorRT::EdgeLLM->load(
    $engine_dir,
    cuda_graph => $cuda_graph ? 1 : 0,
);
my $load_s = time() - $t_load;

my @warmups = ('Hi', 'Hello', 'Test', 'Ping');
for my $i (0 .. $warmup - 1) {
    $llm->generate(
        $warmups[$i % scalar(@warmups)],
        temperature    => 0.0,
        top_k          => 1,
        max_new_tokens => 4,
    );
}

my @prompts = (
    [ 'Q1', 'What was the name of the 44th president of the United States?' ],
    [ 'Q2', 'What is the capital of Japan?' ],
    [ 'Q3', 'Why is the sky blue?' ],
    [ 'Q4', 'What is 17 * 23?' ],
);

my (@rows, @ptoks, @ttfts, @prefills, @tpss, @itls, @walls);
for my $idx (0 .. $#prompts) {
    my ($qid, $prompt) = @{ $prompts[$idx] };
    my $ptok;
    if (defined $override_ptoks[$idx] && $override_ptoks[$idx] > 0) {
        $ptok = $override_ptoks[$idx];
    } elsif ($llm->can('tokenize')) {
        my $tids = eval { $llm->tokenize($prompt) };
        if (defined $tids) {
            $ptok = ref($tids) eq 'ARRAY' ? scalar(@{$tids})
                  : eval { $tids->nelem } // 0;
        }
    }
    $ptok ||= 0;

    my $ts = time();
    $llm->generate($prompt, temperature => 0.0, top_k => 1, max_new_tokens => 1);
    my $ttft_ms = (time() - $ts) * 1000.0;

    $ts = time();
    my ($txt, $ids) = $llm->generate(
        $prompt,
        temperature    => 0.0,
        top_k          => 1,
        max_new_tokens => $max_new_tokens,
    );
    my $tot_ms = (time() - $ts) * 1000.0;

    my $n_gen   = $ids->nelem;
    my $dec_tok = $n_gen > 1 ? $n_gen - 1 : 1;
    my $dec_ms  = ($n_gen > 1 && $tot_ms > $ttft_ms) ? ($tot_ms - $ttft_ms) : $tot_ms;
    my $dec_tps = $dec_tok / ($dec_ms / 1000.0);
    my $itl_ms  = $dec_ms / $dec_tok;
    my $pre_tps = ($ptok > 0 && $ttft_ms > 0) ? ($ptok / ($ttft_ms / 1000.0)) : 0.0;
    my $wall_tps = $tot_ms > 0 ? ($n_gen / ($tot_ms / 1000.0)) : 0.0;

    $txt //= '';
    $txt =~ s/\s+/ /gx;
    $txt =~ s/\A\s+|\s+\z//gx;
    my $preview = substr($txt, 0, 140);

    printf "%s_%s: ptok=%d ttft=%.1fms prefill=%.1ftok/s gen=%d decode=%.2ftok/s itl=%.2fms wall=%.2ftok/s | %s\n",
        $label, $qid, $ptok, $ttft_ms, $pre_tps, $n_gen, $dec_tps, $itl_ms, $wall_tps, $preview;

    push @ptoks,    $ptok;
    push @ttfts,    $ttft_ms;
    push @prefills, $pre_tps;
    push @tpss,     $dec_tps;
    push @itls,     $itl_ms;
    push @walls,    $wall_tps;
    push @rows, {
        qid              => $qid,
        prompt           => $prompt,
        prompt_tokens    => $ptok,
        ttft_ms          => 0 + sprintf('%.2f', $ttft_ms),
        prefill_tok_s    => 0 + sprintf('%.2f', $pre_tps),
        gen_tokens       => $n_gen,
        total_ms         => 0 + sprintf('%.2f', $tot_ms),
        decode_tok_s     => 0 + sprintf('%.2f', $dec_tps),
        itl_ms           => 0 + sprintf('%.2f', $itl_ms),
        wall_clock_tok_s => 0 + sprintf('%.2f', $wall_tps),
        response         => $txt,
    };
}

my $sum_ptok = 0; $sum_ptok += $_ for @ptoks;
my $sum_ttft = 0; $sum_ttft += $_ for @ttfts;
my $agg_pre  = $sum_ttft > 0 ? ($sum_ptok / ($sum_ttft / 1000.0)) : 0.0;
my $mean_dec = 0; $mean_dec += $_ for @tpss;     $mean_dec /= scalar(@tpss);
my $mean_itl = 0; $mean_itl += $_ for @itls;     $mean_itl /= scalar(@itls);
my $mean_wal = 0; $mean_wal += $_ for @walls;    $mean_wal /= scalar(@walls);

printf "SUMMARY_%s: ver=%s bytes=%d load=%.2fs ptok=%s | ttft=%s | prefill=%s | mean_prefill=%.1f | decode=%s | mean_decode=%.2f | mean_itl=%.2f | mean_wall=%.2f\n",
    $label,
    $PDL::ML::Engine::TensorRT::EdgeLLM::VERSION,
    $engine_bytes,
    $load_s,
    join('/', @ptoks),
    join(' / ', map { sprintf('%.1f', $_) } @ttfts),
    join(' / ', map { sprintf('%.1f', $_) } @prefills),
    $agg_pre,
    join(' / ', map { sprintf('%.2f', $_) } @tpss),
    $mean_dec,
    $mean_itl,
    $mean_wal;

if (length $json_out) {
    my $payload = {
        label              => $label,
        driver             => 'PDL::ML::Engine::TensorRT::EdgeLLM',
        driver_version     => $PDL::ML::Engine::TensorRT::EdgeLLM::VERSION,
        engine_bytes       => $engine_bytes,
        engine_gb_decimal  => 0 + sprintf('%.2f', $engine_bytes / 1e9),
        load_s             => 0 + sprintf('%.3f', $load_s),
        cuda_graph         => $cuda_graph ? 1 : 0,
        warmup             => $warmup,
        max_new_tokens     => $max_new_tokens,
        queries            => \@rows,
        agg_prefill_tok_s  => 0 + sprintf('%.2f', $agg_pre),
        mean_decode_tok_s  => 0 + sprintf('%.2f', $mean_dec),
        mean_itl_ms        => 0 + sprintf('%.2f', $mean_itl),
        mean_wall_tok_s    => 0 + sprintf('%.2f', $mean_wal),
    };
    open my $fh, '>:raw', $json_out or die "Cannot write '$json_out': $!\n";
    print {$fh} JSON::PP->new->utf8->canonical->pretty->encode($payload);
    close $fh or die "Cannot close '$json_out': $!\n";
}
