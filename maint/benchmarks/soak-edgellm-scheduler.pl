#!/usr/bin/env perl
# Soak test for the Perl Edge-LLM scheduler: many conversations of mixed length,
# two at a time, until the prompt cache has overflowed many times. Counts failures
# and checks that every answer still knows the secret word of its conversation.
#
# Arguments: ENGINE_DIR CHECKPOINT_DIR [REQUESTS] [MAX_TOKENS_PER_PROMPT] [MAX_SNAPSHOTS]
# Example:   perl soak-edgellm-scheduler.pl /srv/engines/m /srv/models/m 100 40000 32
use strict;
use warnings;
use Time::HiRes qw(time);
require PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler;

my ($engine, $checkpoint, $requests, $max, $snapshots) = @ARGV;
die "need ENGINE_DIR CHECKPOINT_DIR\n" if !defined $checkpoint;
$requests ||= 100;
$max      ||= 40_000;
srand 7;
my $llm = PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler->new(
    engine_dir => $engine, checkpoint_dir => $checkpoint, max_snapshots => $snapshots || 32);
my @words = qw(heron copper violin glacier saffron marble lantern walnut comet harbor);
my @nouns = qw(server cable router packet switch socket kernel driver module buffer);
sub filler { my ($n) = @_; return join ' ', map { $nouns[ rand @nouns ] . int rand 1000 } 1 .. $n / 4.3 }

my (@chats, %busy);
my %n = map { $_ => 0 } qw(done failed wrong reused prompt);
my ($started, $start) = (0, time);
while ($n{done} < $requests) {
    while (keys %busy < 2 && $started < $requests) {
        # Continue a conversation that is idle, or begin one
        my @idle = grep { !$_->{busy} && $_->{size} < $max * 0.8 } @chats;
        my $chat = @idle && rand() < 0.65 ? $idle[ rand @idle ] : undef;
        if (!$chat) {
            my $word = $words[ rand @words ];
            $chat = { word => $word, size => 0, messages => [ { role => 'system', content => "The secret word is $word. " . filler(500 + rand $max / 2) } ] };
            push @chats, $chat;
        }
        push @{ $chat->{messages} }, { role => 'user', content => filler(100 + rand $max / 5) . ' What is the secret word? Answer with the word only.' };
        $chat->{busy} = 1;
        $busy{ $llm->submit($chat->{messages}, max_tokens => 12) } = { chat => $chat, text => '' };
        $started++;
    }
    for my $id (keys %busy) {
        my $c = $llm->next_chunk($id, 0.01) or next;
        my $r = $busy{$id};
        $r->{text} .= $c->{text};
        $r->{prompt} = $c->{prompt_tokens}        if defined $c->{prompt_tokens};
        $r->{reused} = $c->{reused_prompt_tokens} if defined $c->{reused_prompt_tokens};
        next if !$c->{finished};
        delete $busy{$id};
        $n{done}++;
        my $chat = $r->{chat};
        $chat->{busy} = 0;
        if (defined $c->{error}) {
            $n{failed}++;
            print 'request ', $n{done}, ' FAILED: ', substr($c->{error}, 0, 300), "\n";
            pop @{ $chat->{messages} };
            next;
        }
        if ($r->{text} !~ /$chat->{word}/i) { $n{wrong}++; print "expected $chat->{word}, got: $r->{text}\n" }
        push @{ $chat->{messages} }, { role => 'assistant', content => $r->{text} };
        $chat->{size} = $r->{prompt};
        $n{prompt} += $r->{prompt};
        $n{reused} += $r->{reused} || 0;
    }
}
printf "%d requests in %d conversations, %d failed, %d wrong, %d of %d prompt tokens reused, %.0f s\n",
    $n{done}, scalar @chats, @n{qw(failed wrong reused prompt)}, time - $start;
my $s = $llm->status;
print join(' ', map { "$_=$s->{reuse}{$_}" } sort keys %{ $s->{reuse} }), "\n";
exit($n{failed} || $n{wrong} ? 1 : 0);
