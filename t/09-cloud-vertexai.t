use 5.016;
use strict;
use warnings;
use Test::More;
use JSON::PP ();
use PDL::ML::Cloud::VertexAI;

my @calls;
my $mock_http = sub {
    my ($method, $url, $opts) = @_;
    push @calls, { method => $method, url => $url, opts => $opts };
    return {
        success => 1,
        status  => 200,
        reason  => 'OK',
        content => JSON::PP::encode_json({ ok => 1, method => $method, url => $url }),
    };
};

my $client = PDL::ML::Cloud::VertexAI->new(
    project      => 'my-gcp-proj',
    location     => 'us-central1',
    access_token => 'secret-token-xyz',
    http_client  => $mock_http,
);

my $lm = $client->list_models;
is($lm->{ok}, 1, 'list_models succeeded');
like($calls[-1]{url}, qr{\Ahttps://us-central1-aiplatform\.googleapis\.com/v1/projects/my-gcp-proj/locations/us-central1/models\z},
    'list_models hits expected Vertex AI URL');
is($calls[-1]{opts}{headers}{Authorization}, 'Bearer secret-token-xyz', 'Authorization header sent');

$client->upload_model(model => { displayName => 'm1' });
like($calls[-1]{url}, qr{/models:upload\z}, 'upload_model URL');

$client->merge_version_aliases(model_id => '12345', versionAliases => ['production']);
like($calls[-1]{url}, qr{/models/12345:mergeVersionAliases\z}, 'merge_version_aliases URL');

$client->explain('ep-1', [ { x => 1 } ]);
like($calls[-1]{url}, qr{/endpoints/ep-1:explain\z}, 'explain URL');

$client->create_tuning_job(displayName => 'hpt-1');
like($calls[-1]{url}, qr{/hyperparameterTuningJobs\z}, 'create_tuning_job URL');

$client->suggest_trials('study-9', suggestionCount => 2);
like($calls[-1]{url}, qr{/studies/study-9/trials:suggest\z}, 'suggest_trials URL');

$client->report_monitoring_alert(displayName => 'mon-1');
like($calls[-1]{url}, qr{/modelDeploymentMonitoringJobs\z}, 'report_monitoring_alert URL');

$client->sanitize_prompt('tmpl-1', 'hello');
like($calls[-1]{url}, qr{modelarmor\.us-central1\.rep\.googleapis\.com/.*/templates/tmpl-1:sanitizeUserPrompt\z},
    'sanitize_prompt URL');

$client->sanitize_response('tmpl-1', 'world');
like($calls[-1]{url}, qr{:sanitizeModelResponse\z}, 'sanitize_response URL');

$client->deidentify_pii('alice@example.com');
like($calls[-1]{url}, qr{dlp\.googleapis\.com/v2/projects/my-gcp-proj/locations/us-central1/content:deidentify\z},
    'deidentify_pii URL');

# Validation checks
ok(!eval { PDL::ML::Cloud::VertexAI->new(project => 'BAD_PROJ', http_client => $mock_http); 1 },
    'invalid project croaks');
ok(!eval { $client->explain('../escape', []); 1 },
    'invalid endpoint_id croaks');

# Error handling must never leak access_token
my $err_client = PDL::ML::Cloud::VertexAI->new(
    project      => 'my-gcp-proj',
    access_token => 'super-secret-tok',
    http_client  => sub {
        return { success => 0, status => 403, reason => 'Forbidden', content => 'denied super-secret-tok' };
    },
);
eval { $err_client->list_models };
my $err = $@;
like($err, qr/403/, 'non-2xx croaks with HTTP status');
unlike($err, qr/super-secret-tok/, 'error message never leaks access_token');

done_testing;
