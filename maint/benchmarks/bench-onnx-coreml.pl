#!/usr/bin/env perl
# bench-onnx-coreml.pl - latency, CPU time and (optionally) energy of ONNX models on a Mac:
# CPU, GPU and Neural Engine (ANE), fp32 and fp16, one or many ONNX Runtime threads.
#
#   perl maint/benchmarks/bench-onnx-coreml.pl              # about 1 minute, no sudo
#   perl maint/benchmarks/bench-onnx-coreml.pl --power      # adds power and energy
#        [--seconds 5]            measuring time per row
#        [--threads 1,0]          "threads" for the CoreML rows; 0 lets ONNX Runtime choose
#        [--rows cpu:fp32,gpu:fp32,gpu:fp16,ane:fp16]
#        [--models all,mixed]     which of the two models below
#        [--label "arm64 M4"]     name of the machine; the default is the chip name
#
# Needs PDL and PDL::ML::Engine::ONNX 0.018 or later with ONNX Runtime 1.21 or later.
# Needs no model files, no Python and no download: the script writes its two models itself.
#   all    ten 3x3 convolutions with Relu (96 channels, 128x128). Core ML can run all of it.
#   mixed  the same, with one ThresholdedRelu in the middle. ONNX Runtime's CoreML provider does
#          not support that operator, so it stays on the CPU, as a few operators of many real
#          models do. This is where "threads" matters: between runs of the CPU part, ONNX
#          Runtime's threads may keep spinning while they wait for Core ML.
# For "mixed", ONNX Runtime warns on stderr that some nodes were not assigned to CoreML. That is
# intended; add 2>/dev/null to hide it.
# The weights are made up, so the results mean nothing; only the times do.
#
# --power runs "sudo powermetrics" (macOS asks for your password; the script itself needs no
# sudo). Its values are for the whole Mac, so close other programs first. mJ is the energy of one
# run over CPU + GPU + ANE, minus what the idle Mac used. Compare mJ only within one run of this
# script, because the idle power changes from day to day.
#
# Columns: ms and p95 are the median and the 95th percentile of one run(); CPU ms is the CPU time
# (user + system) of this process per run; diff is the largest difference from the CPU fp32
# result, divided by the largest value of that result.
#
# "ane" asks for CPUAndNeuralEngine. Core ML may still choose the CPU, and nothing reports it.
# With --power, the ANE column shows it. In our tests fp32 models never ran on the ANE.
use strict;
use warnings;
use Getopt::Long qw(GetOptions);
use File::Temp qw(tempdir);
use Time::HiRes qw(time sleep);
use PDL::LiteF;
use PDL::ML::Engine::ONNX;

my %opt = (seconds => 5, threads => '1,0', rows => 'cpu:fp32,gpu:fp32,gpu:fp16,ane:fp16', models => 'all,mixed', label => '');
GetOptions(\%opt, 'seconds=f', 'threads=s', 'rows=s', 'models=s', 'label=s', 'power')
    or die "See the comments at the top of $0\n";

my %UNITS   = (gpu => 'CPUAndGPU', ane => 'CPUAndNeuralEngine');
my @rows    = split /,/, $opt{rows};
my @models  = split /,/, $opt{models};
my @threads = split /,/, $opt{threads};
/\A(?:cpu|gpu|ane):fp(?:16|32)\z/ or die "--rows: expected something like gpu:fp16, not '$_'\n" for @rows;
/\A(?:all|mixed)\z/ or die "--models: expected all or mixed, not '$_'\n" for @models;
/\A[0-9]+\z/ or die "--threads: expected numbers, not '$_'\n" for @threads;
die "--seconds must be positive\n" unless $opt{seconds} > 0;

$| = 1;
my $tmp = tempdir(CLEANUP => 1);

# ---------------------------------------------------------------- the models
# An ONNX file is a protobuf message. These few lines write the parts that we need.
sub varint {
    my ($n) = @_;
    my $out = '';
    while ($n >= 0x80) { $out .= chr(($n & 0x7F) | 0x80); $n >>= 7 }
    return $out . chr $n;
}
sub pb_int   { my ($field, $v) = @_; return varint($field << 3) . varint($v) }
sub pb_bytes { my ($field, $v) = @_; return varint($field << 3 | 2) . varint(length $v) . $v }
sub pb_float { my ($field, $v) = @_; return varint($field << 3 | 5) . pack('f<', $v) }

use constant { FLOAT => 1, FLOAT16 => 10 };                                # TensorProto.DataType
sub attr_ints  { my ($name, @v) = @_; return pb_bytes(5, pb_bytes(1, $name) . join('', map { pb_int(8, $_) } @v) . pb_int(20, 7)) }
sub attr_int   { my ($name, $v) = @_; return pb_bytes(5, pb_bytes(1, $name) . pb_int(3, $v) . pb_int(20, 2)) }
sub attr_float { my ($name, $v) = @_; return pb_bytes(5, pb_bytes(1, $name) . pb_float(2, $v) . pb_int(20, 1)) }
sub node {
    my ($op, $in, $out, @attr) = @_;
    return pb_bytes(1, join('', map { pb_bytes(1, $_) } @$in) . pb_bytes(2, $out) . pb_bytes(3, "n_$out") . pb_bytes(4, $op) . join '', @attr);
}
sub value_info {
    my ($name, @shape) = @_;
    my $dims = join '', map { pb_bytes(1, pb_int(1, $_)) } @shape;
    return pb_bytes(1, $name) . pb_bytes(2, pb_bytes(1, pb_int(1, FLOAT) . pb_bytes(2, $dims)));
}

# The bits of float values as IEEE half precision. For |x| < 65504; below 2**-14 becomes 0.
sub half_bits {
    my ($x) = @_;
    my $bits = zeroes(long, $x->dims);
    ${ $bits->get_dataref } = ${ $x->float->copy->get_dataref };
    $bits->upd_data;
    my $mag  = $bits & 0x7FFFFFFF;
    my $half = ($mag - 0x38000000 + 0x1000) >> 13;
    return ($half * ($mag >= 0x38800000) + 0x8000 * ($x < 0))->ushort;
}

my ($CH, $SIZE, $LAYERS) = (96, 128, 10);
sub write_model {
    my ($path, $kind, $prec) = @_;
    my $half = $prec eq 'fp16';
    my ($nodes, $weights, $prev) = ('', '', 'input');
    if ($half) { $nodes .= node('Cast', ['input'], 'input16', attr_int('to', FLOAT16)); $prev = 'input16' }
    my $count = 9 * $CH * $CH;
    for my $i (0 .. $LAYERS - 1) {
        # Uniform weights of variance 2 / (9 * channels), which keeps the values in range from
        # layer to layer. Not from random(), so that every machine gets the same model.
        my $w = sin((sequence(double, $count) + $i * $count) * 12.9898) * 43758.5453;
        $w = (($w - $w->floor - 0.5) * sqrt(12 * 2 / (9 * $CH)))->float;
        my $raw = ${ ($half ? half_bits($w) : $w)->copy->get_dataref };
        $weights .= pb_bytes(5, join('', map { pb_int(1, $_) } $CH, $CH, 3, 3) . pb_int(2, $half ? FLOAT16 : FLOAT)
            . pb_bytes(8, "w$i") . pb_bytes(9, $raw));
        $nodes .= node('Conv', [ $prev, "w$i" ], "conv$i", attr_ints('kernel_shape', 3, 3), attr_ints('pads', 1, 1, 1, 1));
        $prev = $i == $LAYERS - 1 && !$half ? 'output' : "relu$i";
        $nodes .= node('Relu', ["conv$i"], $prev);
        next unless $kind eq 'mixed' && $i == int($LAYERS / 2) - 1;
        if ($half) { $nodes .= node('Cast', [$prev], 'cpu_in', attr_int('to', FLOAT)); $prev = 'cpu_in' }
        $nodes .= node('ThresholdedRelu', [$prev], 'cpu_out', attr_float('alpha', 0.01));
        $prev = 'cpu_out';
        if ($half) { $nodes .= node('Cast', [$prev], 'back16', attr_int('to', FLOAT16)); $prev = 'back16' }
    }
    $nodes .= node('Cast', [$prev], 'output', attr_int('to', FLOAT)) if $half;
    my @shape = (1, $CH, $SIZE, $SIZE);
    my $graph = $nodes . pb_bytes(2, "conv_$kind") . $weights
        . pb_bytes(11, value_info('input', @shape)) . pb_bytes(12, value_info('output', @shape));
    open my $fh, '>:raw', $path or die "$path: $!\n";
    print {$fh} pb_int(1, 9), pb_bytes(7, $graph), pb_bytes(8, pb_int(2, 17));    # IR version 9, opset 17
    close $fh or die "$path: $!\n";
    return $path;
}

# ---------------------------------------------------------------- power (optional)
# A child process stamps every line of powermetrics with its arrival time.
my ($power_file, $power_pid) = ("$tmp/power.txt");
sub power_samples {
    open my $fh, '<', $power_file or return;
    return map { /^([\d.]+) (CPU|GPU|ANE) Power:\s*([\d.]+) mW/ ? [ $1, $2, $3 / 1000 ] : () } <$fh>;
}
sub power_start {
    system('sudo', '-v') == 0 or die "sudo failed; run without --power\n";
    defined($power_pid = fork) or die "fork: $!\n";
    if (!$power_pid) {
        exec $^X, '-MTime::HiRes=time', '-e', <<'STAMP', $power_file or die "exec: $!\n";
            open my $out, '>', shift or die; select $out; $| = 1;
            my $pid = open my $in, '-|', qw(sudo -n powermetrics --samplers cpu_power,gpu_power,ane_power -i 500 -b 1) or die;
            while (<$in>) { printf '%.3f %s', time, $_ }
STAMP
    }
    for (1 .. 40) { sleep 0.25; return if power_samples() }
    die "powermetrics gives no values; run without --power\n";
}
sub power_mean {    # mean W of the samples that lie inside ($from, $to); each covers 0.5 s
    my ($from, $to) = @_;
    sleep 0.3;
    my (%sum, %n);
    for my $s (power_samples()) {
        next if $s->[0] < $from + 0.6 || $s->[0] > $to + 0.1;
        $sum{ $s->[1] } += $s->[2];
        $n{ $s->[1] }++;
    }
    return { map { $_ => $sum{$_} / $n{$_} } keys %sum };
}
END { my $status = $?; if ($power_pid) { kill 'TERM', $power_pid; waitpid $power_pid, 0 } $? = $status }

# ---------------------------------------------------------------- measuring
sub cpu_seconds { my ($user, $system) = times; return $user + $system }

sub measure {
    my ($path, $dev, $threads, $input) = @_;
    my $eng = PDL::ML::Engine::ONNX->load($path, $dev eq 'cpu' ? (device => 'cpu')
        : (device => 'coreml', threads => $threads, coreml => { compute_units => $UNITS{$dev} }));
    my $out;
    $out = $eng->run({ input => $input })->{output} for 1 .. 5;    # the first run includes compilation
    my ($cpu0, $start, @ms) = (cpu_seconds(), time);
    my $now = $start;
    while ($now - $start < $opt{seconds}) {
        $eng->run({ input => $input });
        my $t = time;
        push @ms, ($t - $now) * 1000;
        $now = $t;
    }
    my $cpu = (cpu_seconds() - $cpu0) * 1000 / @ms;
    my $ms  = pdl(@ms);
    return { ms => $ms->pct(0.5)->sclr, p95 => $ms->pct(0.95)->sclr, cpu => $cpu, out => $out->copy,
             watt => $opt{power} ? power_mean($start, $now) : {} };
}

my $chip = $^O eq 'darwin' ? `sysctl -n machdep.cpu.brand_string 2>/dev/null` : '';
chomp $chip;
my $label = $opt{label} || $chip || $^O;
printf "Machine: %s\nPerl %vd | PDL %s | PDL::ML::Engine::ONNX %s | ONNX Runtime %s\n", $label, $^V, $PDL::VERSION,
    PDL::ML::Engine::ONNX->VERSION, PDL::ML::Engine::ONNX->backend_version;

if (!grep { $_ eq 'coreml' } PDL::ML::Engine::ONNX->available_devices) {
    print "This ONNX Runtime has no CoreML, so only the CPU rows are measured.\n";
    @rows = grep { /^cpu/ } @rows or exit 0;
}

my $idle = {};
if ($opt{power}) {
    power_start();
    print "Measuring the idle Mac for 6 seconds.\n";
    my $t = time;
    sleep 6;
    $idle = power_mean($t, time);
    die "powermetrics gives no CPU, GPU and ANE values; run without --power\n" if 3 != keys %$idle;
    printf "Idle: CPU %.1f W, GPU %.1f W, ANE %.1f W\n", @$idle{qw(CPU GPU ANE)};
}

my $input = (sin(sequence(double, $SIZE, $SIZE, $CH, 1) * 12.9898) * 2)->float;
my @head  = ('Machine', 'Model', 'Device', 'Precision', 'threads', 'ms', 'p95', 'CPU ms', 'diff',
             $opt{power} ? ('CPU W', 'GPU W', 'ANE W', 'mJ') : ());
for my $kind (@models) {
    my %path = map { $_ => write_model("$tmp/$kind.$_.onnx", $kind, $_) } qw(fp32 fp16);
    my $ref  = PDL::ML::Engine::ONNX->load($path{fp32}, device => 'cpu')->run({ input => $input })->{output}->copy;
    print "\nMeasuring the model '$kind'.\n";
    my $table = '| ' . join(' | ', @head) . " |\n" . '|---' x @head . "|\n";
    for my $row (@rows) {
        my ($dev, $prec) = split /:/, $row;
        for my $threads ($dev eq 'cpu' ? 0 : @threads) {
            my $m    = measure($path{$prec}, $dev, $threads, $input);
            my $diff = (($m->{out} - $ref)->abs->max / $ref->abs->max)->sclr;
            my @cell = ($label, $kind, $dev, $prec, $threads || 'default', map({ sprintf '%.2f', $_ } @$m{qw(ms p95 cpu)}), sprintf('%.1e', $diff));
            if ($opt{power}) {
                my $w = $m->{watt};
                my $all = 3 == keys %$w;
                my $over = 0;
                if ($all) { $over += $w->{$_} - $idle->{$_} for keys %$w }
                push @cell, map({ defined $w->{$_} ? sprintf('%.1f', $w->{$_}) : '-' } qw(CPU GPU ANE)),
                    $all ? sprintf('%.0f', $over * $m->{ms}) : '-';
            }
            $table .= '| ' . join(' | ', @cell) . " |\n";
        }
    }
    print "\n$table";    # in one piece, so that the warnings of ONNX Runtime do not split it
}
