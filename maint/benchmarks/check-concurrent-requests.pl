#!/usr/bin/env perl
# Check that a server gives the same greedy answer to a request when it runs
# alone and when it runs beside another one. A difference that appears early, or
# in most pairs, means that requests disturb each other. Uses only core modules.
#
# Arguments: BASE_URL MODEL [TOKENS]
# Example:   perl check-concurrent-requests.pl http://127.0.0.1:8012/v1 my-model 200
use strict;
use warnings;
use HTTP::Tiny;
use JSON::PP;

my ($url, $model, $tokens) = @ARGV;
die "need BASE_URL MODEL\n" if !defined $model;
$tokens ||= 200;
my @prompts = map { "$_ Reply with only one Perl code block." } (
    'Write a Perl sub to_roman($n) for 1..3999.',
    'Write a Perl sub that merges overlapping intervals given as array refs.',
    'Write a Perl sub that parses one CSV line with quoted fields. Use no modules.',
    'Write a Perl sub that sorts names so that dependencies come first.',
    'Write a Perl sub that says whether an IPv4 address is in a CIDR network.',
    'Write a Perl package LRU with new, get, and set.',
    'Write a Perl sub that counts the words in a file and prints the ten most common.',
    'Write a Perl sub that converts a decimal number to any base from 2 to 36.',
);
sub ask {
    my ($prompt) = @_;
    my $r = HTTP::Tiny->new(timeout => 600)->post("$url/chat/completions", { headers => { 'Content-Type' => 'application/json' },
        content => encode_json({ model => $model, messages => [ { role => 'user', content => $prompt } ], temperature => 0,
            max_tokens => $tokens, chat_template_kwargs => { enable_thinking => JSON::PP::false } }) });
    die "$r->{status} $r->{content}\n" if !$r->{success};
    return decode_json($r->{content})->{choices}[0]{message}{content};
}
sub pair {
    my @p = @_;
    my @fh;
    for my $i (0 .. $#p) {
        my $pid = open($fh[$i], '-|') // die "fork: $!\n";
        if (!$pid) { binmode STDOUT, ':utf8'; print ask($p[$i]); exit 0 }
        binmode $fh[$i], ':utf8';
    }
    return map { my $h = $_; local $/; scalar <$h> } @fh;
}
sub common { my ($x, $y) = @_; my $n = 0; $n++ while $n < length $x && $n < length $y && substr($x, $n, 1) eq substr($y, $n, 1); return $n }

my @alone = map { ask($_) } @prompts;
my @again = map { ask($_) } @prompts;
my ($same_alone, $same_pair) = (0, 0);
for my $i (0 .. $#prompts) {
    my ($x) = pair($prompts[$i], $prompts[ ($i + 1) % @prompts ]);
    my ($a, $p) = (common($alone[$i], $again[$i]), common($alone[$i], $x));
    my $len = length $alone[$i];
    $same_alone += $alone[$i] eq $again[$i];
    $same_pair  += $alone[$i] eq $x;
    printf "%d: %4d characters; alone twice: %s; beside another: %s\n", $i + 1, $len,
        $a == $len ? 'same' : "differs at $a", $p == $len ? 'same' : "differs at $p";
}
printf "same when repeated alone: %d of %d; same beside another request: %d of %d\n", $same_alone, scalar @prompts, $same_pair, scalar @prompts;
