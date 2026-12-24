#!/usr/bin/env perl
use strict;
use warnings;
use Getopt::Long qw(GetOptions);
use Time::HiRes qw(time);
use PDL::LiteF;
use PDL::ML::Engine::ONNX;

my $model_path = '';
my $iters      = 500;
my $provider   = 'cpu';

GetOptions(
    'model=s'    => \$model_path,
    'iters=i'    => \$iters,
    'provider=s' => \$provider,
) or die 'Usage: perl bench-onnx-latency.pl --model <identity.onnx> [--iters 500] [--provider cpu|coreml|cuda]' . "\n";

die "Provide --model <path-to-onnx-model>\n" unless $model_path && -f $model_path;

my $eng   = PDL::ML::Engine::ONNX->new(model_path => $model_path, provider => $provider);
my $input = sequence(float, 16);

sub percentile {
    my ($sorted, $p) = @_;
    my $idx = int($p * @$sorted);
    $idx = $#$sorted if $idx > $#$sorted;
    return $sorted->[$idx];
}

for my $mode (qw(run run_dlpack)) {
    next unless $eng->can($mode);
    $eng->$mode({ x => $input }) for 1 .. 10; # warmup
    my @ms;
    for (1 .. $iters) {
        my $t0 = time();
        $eng->$mode({ x => $input });
        push @ms, (time() - $t0) * 1000.0;
    }
    my @sorted = sort { $a <=> $b } @ms;
    printf "| `%s (%s)` | `%s()` | `%.4f` | `%.4f` | `%.4f` |\n",
        $^O, $provider, $mode,
        percentile(\@sorted, 0.50), percentile(\@sorted, 0.95), percentile(\@sorted, 0.99);
}
