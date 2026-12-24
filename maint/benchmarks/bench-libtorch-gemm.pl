#!/usr/bin/env perl
use strict;
use warnings;
use Getopt::Long qw(GetOptions);
use Time::HiRes qw(time);
use PDL::LiteF;
use PDL::ML::Engine::LibTorch;

my $device = 'mps:0';
my $iters  = 100;
my $label  = '';

GetOptions(
    'device=s' => \$device,
    'iters=i'  => \$iters,
    'label=s'  => \$label,
) or die 'Usage: perl bench-pdl-ml-apple-silicon.pl [--device mps:0|cuda:0|cpu] [--iters 100] [--label "arm64 M5 (mps:0)"]' . "\n";

my $chip = '';
if ($^O eq 'darwin') {
    $chip = `sysctl -n machdep.cpu.brand_string 2>/dev/null`;
    chomp $chip;
}
$label ||= ($chip ? "$chip ($device)" : "$^O ($device)");

my $torch_ver = eval { PDL::ML::Engine::LibTorch->torch_version }
             // eval { $PDL::ML::Engine::LibTorch::VERSION }
             // 'unknown';

printf "=== PDL::ML Fleet Benchmark ===\n";
printf "Device:   %s\n", $label;
printf "Perl:     %s | PDL: %s | LibTorch: %s\n\n", $^V, $PDL::VERSION, $torch_ver;

# --- Section 1: Quantization Metrics (256x2048 GEMM, f32 / f16 / bf16) ---
{
    my ($m, $k, $n) = (256, 2048, 256);
    my $a32    = PDL::ML::Engine::LibTorch::Tensor->randn([ $m, $k ], device => $device);
    my $b32    = PDL::ML::Engine::LibTorch::Tensor->randn([ $k, $n ], device => $device);
    my $ref    = $a32->matmul($b32)->to_pdl->float;
    my $ref_l2 = sqrt(($ref ** 2)->sum)->sclr;
    my $flops  = 2.0 * $m * $k * $n;

    my (@gflops, @max_abs, @rel_l2);
    for my $dt (qw(f32 f16 bf16)) {
        my $a = $dt eq 'f32' ? $a32 : $a32->to_dtype($dt);
        my $b = $dt eq 'f32' ? $b32 : $b32->to_dtype($dt);
        $a->matmul($b) for 1 .. 5; # warmup
        my $t0 = time();
        my $c;
        $c = $a->matmul($b) for 1 .. $iters;
        my $out  = ($dt eq 'f32' ? $c : $c->to_dtype('f32'))->to_pdl->float;
        my $dt_s = time() - $t0;
        my $gf   = ($flops * $iters) / $dt_s / 1e9;
        my $diff = $out - $ref;
        my $ma   = abs($diff)->max->sclr;
        my $rl   = $ref_l2 > 0 ? sqrt(($diff ** 2)->sum)->sclr / $ref_l2 : 0.0;
        push @gflops,  sprintf('%.0f', $gf);
        push @max_abs, ($dt eq 'f32' ? '0' : sprintf('%.6f', $ma));
        push @rel_l2,  ($dt eq 'f32' ? '0' : sprintf('%.6f', $rl));
    }
    print "## 1. Quantization Metrics (256x2048 GEMM, f32 / f16 / bf16)\n";
    printf "| `%s` | `%s` | `f32 / f16 / bf16` | `4 / 2 / 2 B` | `%s` | `%s` | `%s` |\n\n",
        $label, $torch_ver,
        join(' / ', @gflops), join(' / ', @max_abs), join(' / ', @rel_l2);
}

# --- Section 2: Accelerator Size-Sweep (N = 64..1024, FP32 GEMM, GFLOP/s) ---
{
    my @sizes = (64, 128, 256, 512, 1024);
    my @vals;
    for my $sz (@sizes) {
        my $a = PDL::ML::Engine::LibTorch::Tensor->randn([ $sz, $sz ], device => $device);
        my $b = PDL::ML::Engine::LibTorch::Tensor->randn([ $sz, $sz ], device => $device);
        $a->matmul($b) for 1 .. 5;
        my $t0 = time();
        my $c;
        $c = $a->matmul($b) for 1 .. $iters;
        $c->to_pdl; # sync
        my $dt_s = time() - $t0;
        my $gf   = (2.0 * $sz * $sz * $sz * $iters) / $dt_s / 1e9;
        push @vals, sprintf('%.2f', $gf);
    }
    print "## 2. Accelerator Size-Sweep (N = 64..1024, FP32 GEMM, GFLOP/s)\n";
    printf "| `%s` | `%s` | %s |\n\n",
        $label, $torch_ver, join(' | ', map { "`$_`" } @vals);
}

# --- Section 3: Resident vs. Copy-per-Iter GEMM (256x2048 FP32, GFLOP/s) ---
{
    my ($m, $k, $n) = (256, 2048, 256);
    my $flops = 2.0 * $m * $k * $n;
    print "## 3. Resident vs. Copy-per-Iter GEMM (256x2048 FP32, GFLOP/s)\n";
    for my $dev ($device, ($device eq 'cpu' ? () : 'cpu')) {
        my $a_dev = PDL::ML::Engine::LibTorch::Tensor->randn([ $m, $k ], device => $dev);
        my $b_dev = PDL::ML::Engine::LibTorch::Tensor->randn([ $k, $n ], device => $dev);
        my $a_pdl = $a_dev->to_pdl->float;
        my $b_pdl = $b_dev->to_pdl->float;

        # Resident
        $a_dev->matmul($b_dev) for 1 .. 5;
        my $t0 = time();
        my $c;
        $c = $a_dev->matmul($b_dev) for 1 .. $iters;
        $c->to_pdl;
        my $res_gf = ($flops * $iters) / (time() - $t0) / 1e9;

        # Copy-per-iter
        my $t1 = time();
        for (1 .. $iters) {
            my $ta = PDL::ML::Engine::LibTorch::Tensor->from_pdl($a_pdl, device => $dev);
            my $tb = PDL::ML::Engine::LibTorch::Tensor->from_pdl($b_pdl, device => $dev);
            $ta->matmul($tb)->to_pdl;
        }
        my $cpy_gf = ($flops * $iters) / (time() - $t1) / 1e9;
        my $ratio  = $cpy_gf > 0 ? $res_gf / $cpy_gf : 0;
        my $type   = $dev eq 'cpu' ? 'CPU' : 'Accelerator';
        printf "| `%s (%s)` | %s | `%s` | `%.2f` | `%.2f` | `%.1fx` |\n",
            ($chip || $^O), $dev, $type, $torch_ver, $res_gf, $cpy_gf, $ratio;
    }
}
