#!/usr/bin/env perl
# Show how much of a prompt the Edge-LLM scheduler reuses in typical chats.
#
# Arguments: ENGINE_DIR CHECKPOINT_DIR [PROMPT_WORDS]
# Example:   perl bench-edgellm-reuse.pl /srv/engines/m /srv/models/m 300
use strict;
use warnings;
use Time::HiRes qw(time);
require PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler;

my ($engine, $checkpoint, $words) = @ARGV;
die "need ENGINE_DIR CHECKPOINT_DIR\n" if !defined $checkpoint;
$words ||= 300;
my $llm = PDL::ML::Engine::TensorRT::EdgeLLM::Scheduler->new(engine_dir => $engine, checkpoint_dir => $checkpoint);

my $serial = 0;
sub filler { my $n = ++$serial; return join ' ', map { "Item $n-$_ is ready." } 1 .. $words }
sub ask {
    my ($label, $messages, %opts) = @_;
    my $id = $llm->submit($messages, max_tokens => 60, %opts);
    my ($start, $first, $text, %last) = (time, undef, '');
    while (1) {
        my $c = $llm->next_chunk($id, 1) or next;
        $first //= time;
        $text .= $c->{text};
        %last = (%last, %{$c});
        last if $c->{finished};
    }
    printf "%-46s %6d tokens, %6d reused, first %5.2f s%s\n", $label, $last{prompt_tokens},
        $last{reused_prompt_tokens} // -1, $first - $start, defined $last{error} ? " ERROR $last{error}" : '';
    return $text;
}

for my $think (0, 1) {
    my @o = (enable_thinking => $think, skip_special_tokens => 0);
    print "== thinking ", ($think ? 'on' : 'off'), "\n";
    my @chat = ({ role => 'system', content => filler() }, { role => 'user', content => 'How many items? Be brief.' });
    my $a = ask('new conversation', \@chat, @o);
    ask('exactly the same again', \@chat, @o);
    ask('same system prompt, other question', [ $chat[0], { role => 'user', content => 'Name the third item.' } ], @o);
    $a =~ s/<\|im_end\|>.*//s;
    ask('second question in the conversation', [ @chat, { role => 'assistant', content => $a }, { role => 'user', content => 'And the last?' } ], @o);

    my @tools = ({ type => 'function', function => { name => 'read', description => 'Read a file',
        parameters => { type => 'object', properties => { path => { type => 'string' } }, required => ['path'] } } });
    my @work = ({ role => 'system', content => filler() }, { role => 'user', content => 'Read notes.txt and sum it up.' });
    my $t = ask('request with tools', \@work, @o, tools => \@tools);
    print "   model wrote: ", $t =~ s/\s+/ /gr, "\n";
    my ($reasoning) = $t =~ m{\A(.*?)</think>}s;
    push @work, { role => 'assistant', content => '', (defined $reasoning ? (reasoning_content => $reasoning) : ()),
        tool_calls => [ { id => 'c1', type => 'function', function => { name => 'read', arguments => '{"path":"notes.txt"}' } } ] },
        { role => 'tool', tool_call_id => 'c1', content => 'Buy milk. ' . filler() };
    ask('tool result added', \@work, @o, tools => \@tools);
}
my $s = $llm->status;
print join(' ', map { "$_=$s->{reuse}{$_}" } sort keys %{ $s->{reuse} }), "\n";
