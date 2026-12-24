#!/usr/bin/env perl
use strict;
use warnings;
use Getopt::Long qw(GetOptions);
use Time::HiRes qw(time);
use PDL::LiteF;
use PDL::ML::NDArray;

my $rss_iters  = 10_000;
my $fork_procs = 50;

GetOptions(
    'rss-iters=i'  => \$rss_iters,
    'fork-procs=i' => \$fork_procs,
) or die 'Usage: perl bench-dlpack-handoff.pl [--rss-iters 10000] [--fork-procs 50]' . "\n";

sub rss_kb {
    if ($^O eq 'linux' && open my $fh, '<', '/proc/self/status') {
        while (<$fh>) { return $1 if /^VmRSS:\s+(\d+)\s+kB/; }
    }
    if ($^O eq 'darwin') {
        my $kb = `ps -o rss= -p $$ 2>/dev/null`;
        chomp $kb;
        return int($kb || 0);
    }
    return 0;
}

print "## DLPack Handoff Latency (1 MB, 16 MB, 256 MB)\n";
for my $mb (1, 16, 256) {
    my $nelem = int(($mb * 1024 * 1024) / 4);
    my $pdl   = zeroes(float, $nelem);
    my $nd    = PDL::ML::NDArray->from_pdl($pdl);
    my $t0    = time();
    my $cap   = $nd->to_dlpack();
    my $us    = (time() - $t0) * 1e6;
    undef $cap;
    printf "| `%d MB` | `%.1f us` |\n", $mb, $us;
}

my $small = PDL::ML::NDArray->from_pdl(zeroes(float, 1024));
my $rss0  = rss_kb();
for (1 .. $rss_iters) {
    my $cap = $small->to_dlpack();
    undef $cap;
}
my $rss1 = rss_kb();
printf "\nRSS delta (%d export/drop iters): %+d kB\n", $rss_iters, ($rss1 - $rss0);

if ($^O ne 'MSWin32' && $fork_procs > 0) {
    my $ok = 0;
    for (1 .. $fork_procs) {
        my $pid = fork();
        die "fork failed: $!" unless defined $pid;
        if ($pid == 0) {
            my $cap = $small->to_dlpack();
            undef $cap;
            exit 0;
        }
        waitpid($pid, 0);
        $ok++ if $? == 0;
    }
    printf "Fork stress: %d/%d children exited 0\n", $ok, $fork_procs;
}
