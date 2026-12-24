#!/usr/bin/env perl
use strict;
use warnings;
use File::Temp qw(tempdir);
use File::Spec;
use Getopt::Long qw(GetOptions);
use Time::HiRes qw(time);
use PDL::LiteF;
use PDL::IO::Safetensors qw(rsafetensors wsafetensors);

my $mb = 100;
GetOptions('mb=i' => \$mb)
    or die 'Usage: perl bench-safetensors.pl [--mb 100]' . "\n";

my $dir   = tempdir(CLEANUP => 1);
my $path  = File::Spec->catfile($dir, 'bench.safetensors');
my $nelem = int(($mb * 1024 * 1024) / 4);
my $w     = sequence(float, $nelem);

my $t0 = time();
wsafetensors({ weight => $w }, $path);
my $w_s   = time() - $t0;
my $bytes = -s $path;

my $t1  = time();
my $out = rsafetensors($path);
my $r_s = time() - $t1;

my $w_mbps = ($bytes / (1024 * 1024)) / $w_s;
my $r_mbps = ($bytes / (1024 * 1024)) / $r_s;
my $max_d  = abs($out->{weight} - $w)->max->sclr;

# Verify fail-closed rejection of PDL_IND (indx)
my $ind_rejected = 0;
eval {
    wsafetensors({ bad_idx => indx(1, 2, 3) }, File::Spec->catfile($dir, 'ind.safetensors'));
    1;
} or do { $ind_rejected = 1; };

printf "| `%s` | `%.1f MB/s` | `%.1f MB/s` | `max_diff=%.6g` | `PDL_IND_rejected=%d` |\n",
    $^O, $w_mbps, $r_mbps, $max_d, $ind_rejected;
