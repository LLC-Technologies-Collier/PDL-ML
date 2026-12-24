#!/usr/bin/env perl
use strict;
use warnings;
use File::Temp qw(tempdir);
use File::Spec;
use Getopt::Long qw(GetOptions);
use Time::HiRes qw(time);
use PDL::LiteF;
use PDL::ML::Engine::LibTorch;
use PDL::ML::Engine::LibTorch::LoRA;

my $device = 'cpu';
my ($in_dim, $out_dim, $rank) = (2048, 2048, 16);

GetOptions(
    'device=s'  => \$device,
    'in-dim=i'  => \$in_dim,
    'out-dim=i' => \$out_dim,
    'rank=i'    => \$rank,
) or die 'Usage: perl bench-lora-roundtrip.pl [--device cpu|mps:0|cuda:0] [--in-dim 2048] [--out-dim 2048] [--rank 16]' . "\n";

my $dir  = tempdir(CLEANUP => 1);
my $path = File::Spec->catfile($dir, 'lora_adapter.safetensors');

my $lora = PDL::ML::Engine::LibTorch::LoRA->new(
    in_features  => $in_dim,
    out_features => $out_dim,
    rank         => $rank,
    device       => $device,
);
my $x   = PDL::ML::Engine::LibTorch::Tensor->randn([ 4, $in_dim ], device => $device);
my $ref = $lora->forward($x)->to_pdl->float;

my $t0 = time();
$lora->save($path);
my $save_ms = (time() - $t0) * 1000.0;
my $bytes   = -s $path;

my $t1 = time();
my $reloaded = PDL::ML::Engine::LibTorch::LoRA->load($path, device => $device);
my $load_ms  = (time() - $t1) * 1000.0;

my $out      = $reloaded->forward($x)->to_pdl->float;
my $max_diff = abs($out - $ref)->max->sclr;

printf "| `%s (%s)` | `%.2f ms` | `%.2f ms` | `%d B` | `%.6g` |\n",
    $^O, $device, $save_ms, $load_ms, $bytes, $max_diff;
