package PDL::ML::Cloud::VertexAI;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use HTTP::Tiny ();
use JSON::PP ();
use Scalar::Util qw(looks_like_number);

our $VERSION = '0.006';

my $GCP_LOC_RE  = qr/\A[a-z0-9-]+\z/;
my $RESOURCE_RE = qr/\A[A-Za-z0-9._-]+\z/;

sub CLONE_SKIP { 1 }

sub _validate_gcp_id {
    my ($val, $label) = @_;
    croak "$label is required" unless defined $val && length $val;
    croak "Invalid $label '$val'" unless $val =~ $GCP_LOC_RE;
    return $val;
}

sub _validate_resource_id {
    my ($val, $label) = @_;
    croak "$label is required" unless defined $val && length $val;
    croak "Invalid $label '$val'"
        if $val eq '.' || $val eq '..' || $val !~ $RESOURCE_RE;
    return $val;
}

sub new {
    my ($class, %opts) = @_;
    my $project  = _validate_gcp_id($opts{project}, 'project');
    my $location = _validate_gcp_id(
        defined $opts{location} ? $opts{location} : 'us-central1',
        'location',
    );
    my $timeout = defined $opts{timeout} ? $opts{timeout} : 30;
    croak 'timeout must be a positive number'
        unless looks_like_number($timeout) && $timeout > 0;

    my $access_token = $opts{access_token};
    my $http_client  = $opts{http_client};
    if (defined $http_client) {
        croak 'http_client must be a coderef' unless ref($http_client) eq 'CODE';
    }

    my $auth;
    if (!defined $access_token && !defined $http_client) {
        my $has_auth = eval { require Google::Auth; 1 };
        if (!$has_auth) {
            croak 'Provide access_token or http_client, or install Google::Auth';
        }
        $auth = Google::Auth->new;
    }

    return bless {
        project      => $project,
        location     => $location,
        timeout      => $timeout,
        access_token => $access_token,
        http_client  => $http_client,
        auth         => $auth,
        ua           => HTTP::Tiny->new(verify_SSL => 1, timeout => $timeout),
    }, $class;
}

sub _get_token {
    my ($self) = @_;
    return $self->{access_token} if defined $self->{access_token};
    return '' if defined $self->{http_client};
    my $tok = $self->{auth}->get_access_token;
    croak 'Failed to acquire access token from Google::Auth'
        unless defined $tok && length $tok;
    return $tok;
}

sub _aiplatform_base {
    my ($self) = @_;
    my ($proj, $loc) = ($self->{project}, $self->{location});
    return "https://$loc-aiplatform.googleapis.com/v1/projects/$proj/locations/$loc";
}

sub _request {
    my ($self, $method, $url, $payload) = @_;
    my $token = $self->_get_token;
    my %headers = (
        'Accept' => 'application/json',
    );
    $headers{'Authorization'} = "Bearer $token" if defined $token && length $token;

    my %req_opts = (headers => \%headers);
    if (defined $payload) {
        $headers{'Content-Type'} = 'application/json';
        $req_opts{content} = JSON::PP::encode_json($payload);
    }

    my $res = $self->{http_client}
        ? $self->{http_client}->($method, $url, \%req_opts)
        : $self->{ua}->request($method, $url, \%req_opts);

    if (!$res || !$res->{success}) {
        my $status = $res->{status} // 'unknown';
        my $reason = $res->{reason} // 'request failed';
        my $body   = defined $res->{content} ? $res->{content} : '';
        if (defined $token && length $token) {
            $body =~ s/\Q$token\E/[REDACTED]/g;
        }
        croak "VertexAI HTTP $status ($reason): $body";
    }

    return {} unless defined $res->{content} && length $res->{content};
    my $decoded = eval { JSON::PP::decode_json($res->{content}) };
    croak "Invalid JSON response from VertexAI: $@" unless defined $decoded;
    return $decoded;
}

sub upload_model {
    my ($self, %opts) = @_;
    my $url = $self->_aiplatform_base . '/models:upload';
    return $self->_request('POST', $url, \%opts);
}

sub list_models {
    my ($self) = @_;
    my $url = $self->_aiplatform_base . '/models';
    return $self->_request('GET', $url);
}

sub merge_version_aliases {
    my ($self, %opts) = @_;
    my $model_id = _validate_resource_id(delete $opts{model_id}, 'model_id');
    my $url = $self->_aiplatform_base . "/models/$model_id:mergeVersionAliases";
    return $self->_request('POST', $url, \%opts);
}

sub explain {
    my ($self, $endpoint_id, $instances, %opts) = @_;
    _validate_resource_id($endpoint_id, 'endpoint_id');
    croak 'instances must be an arrayref' unless ref($instances) eq 'ARRAY';
    my $url = $self->_aiplatform_base . "/endpoints/$endpoint_id:explain";
    return $self->_request('POST', $url, { instances => $instances, %opts });
}

sub create_tuning_job {
    my ($self, %opts) = @_;
    my $url = $self->_aiplatform_base . '/hyperparameterTuningJobs';
    return $self->_request('POST', $url, \%opts);
}

sub suggest_trials {
    my ($self, $study_id, %opts) = @_;
    _validate_resource_id($study_id, 'study_id');
    my $url = $self->_aiplatform_base . "/studies/$study_id/trials:suggest";
    return $self->_request('POST', $url, \%opts);
}

sub report_monitoring_alert {
    my ($self, %opts) = @_;
    my $url;
    if (defined $opts{job_id}) {
        my $job_id = _validate_resource_id(delete $opts{job_id}, 'job_id');
        $url = $self->_aiplatform_base . "/modelDeploymentMonitoringJobs/$job_id:searchModelDeploymentMonitoringStatsAnomalies";
    }
    else {
        $url = $self->_aiplatform_base . '/modelDeploymentMonitoringJobs';
    }
    return $self->_request('POST', $url, \%opts);
}

sub sanitize_prompt {
    my ($self, $template, $text) = @_;
    _validate_resource_id($template, 'template');
    croak 'text is required' unless defined $text;
    my ($proj, $loc) = ($self->{project}, $self->{location});
    my $url = "https://modelarmor.$loc.rep.googleapis.com/v1/projects/$proj/locations/$loc/templates/$template:sanitizeUserPrompt";
    return $self->_request('POST', $url, { userPromptData => { text => $text } });
}

sub sanitize_response {
    my ($self, $template, $text) = @_;
    _validate_resource_id($template, 'template');
    croak 'text is required' unless defined $text;
    my ($proj, $loc) = ($self->{project}, $self->{location});
    my $url = "https://modelarmor.$loc.rep.googleapis.com/v1/projects/$proj/locations/$loc/templates/$template:sanitizeModelResponse";
    return $self->_request('POST', $url, { modelResponseData => { text => $text } });
}

sub deidentify_pii {
    my ($self, $text, %opts) = @_;
    croak 'text is required' unless defined $text;
    my ($proj, $loc) = ($self->{project}, $self->{location});
    my $url = "https://dlp.googleapis.com/v2/projects/$proj/locations/$loc/content:deidentify";
    return $self->_request('POST', $url, {
        item => { value => $text },
        %opts,
    });
}

1;
__END__

=head1 NAME

PDL::ML::Cloud::VertexAI - Optional Google Cloud Vertex AI, Model Armor, and DLP client

=head1 SYNOPSIS

    use PDL::ML::Cloud::VertexAI;

    my $client = PDL::ML::Cloud::VertexAI->new(
        project      => 'my-gcp-project',
        location     => 'us-central1',
        access_token => $token,
    );
    my $models = $client->list_models;

=head1 DESCRIPTION

C<PDL::ML::Cloud::VertexAI> is an optional, zero-hard-dependency REST client
for Google Cloud Vertex AI (Model Registry, Explainable AI, Hyperparameter
Tuning / Vizier, Model Monitoring), Model Armor, and Cloud DLP.

For HTTPS requests in production, install L<IO::Socket::SSL> and
L<Mozilla::CA>. For automatic OAuth2 token acquisition, install
L<Google::Auth>, or pass C<access_token> or an injectable C<http_client>
callback directly.

=head1 METHODS

=head2 new

=for ref

Create a Vertex AI cloud client for a GCP project and location.

=for usage

    my $c = PDL::ML::Cloud::VertexAI->new(
        project => $proj, location => 'us-central1',
        access_token => $tok, http_client => $cb, timeout => 30);

Validates C<project> and C<location> against C</\A[a-z0-9-]+\z/>.

=head2 upload_model

=for ref

Upload a model to Vertex AI Model Registry.

=for usage

    my $op = $c->upload_model(model => { displayName => 'fraud-v1' });

=head2 list_models

=for ref

List models in the Vertex AI Model Registry.

=for usage

    my $res = $c->list_models;

=head2 merge_version_aliases

=for ref

Update version aliases on a registered Vertex AI model.

=for usage

    my $res = $c->merge_version_aliases(
        model_id => '12345', versionAliases => ['production']);

=head2 explain

=for ref

Request feature attributions from a Vertex AI Explainable AI endpoint.

=for usage

    my $res = $c->explain($endpoint_id, \@instances, %opts);

=head2 create_tuning_job

=for ref

Create a Vertex AI Hyperparameter Tuning job.

=for usage

    my $job = $c->create_tuning_job(displayName => 'hpt-1', %spec);

=head2 suggest_trials

=for ref

Request trial suggestions from a Vertex AI Vizier study.

=for usage

    my $res = $c->suggest_trials($study_id, suggestionCount => 4);

=head2 report_monitoring_alert

=for ref

Create a Vertex AI Model Monitoring job or query monitoring anomalies.

=for usage

    my $res = $c->report_monitoring_alert(%opts);

=head2 sanitize_prompt

=for ref

Sanitize a user prompt using a Google Cloud Model Armor template.

=for usage

    my $res = $c->sanitize_prompt($template, $text);

=head2 sanitize_response

=for ref

Sanitize a model response using a Google Cloud Model Armor template.

=for usage

    my $res = $c->sanitize_response($template, $text);

=head2 deidentify_pii

=for ref

De-identify PII in text using Google Cloud DLP.

=for usage

    my $res = $c->deidentify_pii($text, deidentifyConfig => \%cfg);

=head1 AUTHOR

C.J. Collier E<lt>cjac@google.comE<gt>

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 Google LLC and contributors.

This library is free software; you can redistribute it and/or modify it under
the same terms as Perl itself.

=cut
