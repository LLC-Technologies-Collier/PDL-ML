use 5.016;
use strict;
use warnings;
use Cwd qw(abs_path);
use File::Find qw(find);
use Getopt::Long qw(GetOptions);
use JSON::PP qw(decode_json);
use POSIX qw(strftime);

my $dist_dir      = '.';
my $new_version   = '';
my $repo          = '';
my $skip_ci_check = 0;
my $dry_run       = 0;

GetOptions(
    'dist=s'        => \$dist_dir,
    'version=s'     => \$new_version,
    'repo=s'        => \$repo,
    'skip-ci-check' => \$skip_ci_check,
    'dry-run'       => \$dry_run,
) or die 'Usage: perl release-dist.pl [--dist DIR] [--version X.YYY] [--repo OWNER/REPO] [--skip-ci-check] [--dry-run]' . "\n";

$dist_dir = abs_path($dist_dir);
chdir $dist_dir or die "chdir $dist_dir failed: $!\n";

# 1. Verify clean git working tree
my $dirty = `git status --porcelain`;
die "Working tree is dirty; commit or stash changes first:\n$dirty" if $dirty;

my $head_sha = `git rev-parse HEAD`;
chomp $head_sha;

# 2. Verify GHA CI is green on HEAD
if (!$skip_ci_check) {
    if (!$repo) {
        my $url = `git remote get-url upstream 2>/dev/null` || `git remote get-url origin 2>/dev/null` || '';
        chomp $url;
        if ($url =~ m{github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$}) {
            $repo = $1;
        }
    }
    die 'Could not detect GitHub repo; pass --repo OWNER/REPO or --skip-ci-check' . "\n" unless $repo;
    my $json = `gh run list -R '$repo' --commit '$head_sha' --json status,conclusion,workflowName 2>/dev/null`;
    my $runs = eval { decode_json($json) } || [];
    die "No GitHub Actions runs found for $repo @ $head_sha (use --skip-ci-check to override)\n" unless @$runs;
    for my $r (@$runs) {
        my $st = $r->{status} // '';
        my $co = $r->{conclusion} // '';
        my $wf = $r->{workflowName} // 'workflow';
        die "CI not green on $repo @ $head_sha: $wf status=$st conclusion=$co\n"
            unless $st eq 'completed' && $co eq 'success';
    }
    print "=== [release] GHA CI green on $repo @ " . substr($head_sha, 0, 8) . " ===\n";
}

# 3. Ensure dot-git/ is excluded in MANIFEST.SKIP if present
if (-d 'dot-git' && -f 'MANIFEST.SKIP') {
    open my $sfh, '<', 'MANIFEST.SKIP' or die "open MANIFEST.SKIP: $!\n";
    my $skip = do { local $/; <$sfh> };
    close $sfh;
    die "MANIFEST.SKIP must exclude ^dot-git/ before cutting a release tarball\n"
        unless $skip =~ /dot-git/;
}

# 4. Discover all .pm files under lib/ and compute next version
my @pm_files;
find(
    sub {
        return unless -f $_ && /\.pm\z/;
        push @pm_files, $File::Find::name;
    },
    'lib'
);
@pm_files = sort @pm_files;
die "No .pm files found under lib/\n" unless @pm_files;

if (!$new_version) {
    my $cur;
    for my $pm (@pm_files) {
        open my $fh, '<', $pm or die "open $pm: $!\n";
        while (my $line = <$fh>) {
            if ($line =~ /our\s+\$VERSION\s*=\s*['"]([0-9]+\.[0-9]+)['"]/) {
                $cur = $1;
                last;
            }
        }
        close $fh;
        last if defined $cur;
    }
    die "Could not detect current \$VERSION in lib/\n" unless defined $cur;
    $new_version = sprintf('%.3f', $cur + 0.001);
}

print "=== [release] Target version: $new_version (dry_run=$dry_run) ===\n";

if ($dry_run) {
    print "Would bump \$VERSION to '$new_version' in:\n";
    print "  $_\n" for @pm_files;
    print "Would stamp Changes and run: perl Makefile.PL && make distcheck && make disttest && make dist\n";
    exit 0;
}

# Bump $VERSION in all lib/**/*.pm
for my $pm (@pm_files) {
    open my $rfh, '<', $pm or die "open $pm: $!\n";
    my $src = do { local $/; <$rfh> };
    close $rfh;
    my $changed = ($src =~ s/(our\s+\$VERSION\s*=\s*)['"][0-9]+\.[0-9]+['"]/$1'$new_version'/g);
    if ($changed) {
        open my $wfh, '>', $pm or die "write $pm: $!\n";
        print {$wfh} $src;
        close $wfh;
    }
}

# Stamp Changes
if (-f 'Changes') {
    my $today = strftime('%Y-%m-%d', gmtime());
    open my $rfh, '<', 'Changes' or die "open Changes: $!\n";
    my $chg = do { local $/; <$rfh> };
    close $rfh;
    if ($chg !~ /^\Q$new_version\E\b/m) {
        $chg =~ s/^(\S.*?\n\n)/$1$new_version  $today\n    - Release $new_version.\n\n/s;
        open my $wfh, '>', 'Changes' or die "write Changes: $!\n";
        print {$wfh} $chg;
        close $wfh;
    }
}

# 5. Build, distcheck, disttest, dist
my $nproc = `nproc 2>/dev/null` || 2;
chomp $nproc;
for my $cmd (
    ['perl', 'Makefile.PL'],
    ['make', "-j$nproc"],
    ['make', 'distcheck'],
    ['make', 'disttest'],
    ['make', 'dist'],
) {
    print '=== [release] Running: ' . join(' ', @$cmd) . " ===\n";
    system(@$cmd) == 0 or die 'Command failed: ' . join(' ', @$cmd) . "\n";
}

# 6. Commit release bump and tag
my @to_add = (@pm_files, (-f 'Changes' ? ('Changes') : ()));
system('git', 'add', @to_add) == 0 or die "git add failed\n";
system('git', 'commit', '-m', "release: v$new_version") == 0 or die "git commit failed\n";
system('git', 'tag', '-a', "v$new_version", '-m', "Release v$new_version") == 0 or die "git tag failed\n";

print "\n=== [release] Release v$new_version prepared locally ===\n";
print "Next steps (run after final review):\n";
print "  1. Upstream Git:  git push upstream main --follow-tags\n";
print "  2. PAUSE / CPAN:  cpan-upload *-v?$new_version.tar.gz   (<= 10 packages / 5 min, dependency-tier order)\n";
print "  3. Debian Salsa:  gbp import-orig -> dpkg-buildpackage -S -us -uc -d -> lintian -I -> push to salsa.debian.org/cjac/*\n";
print "  4. Fedora Rawhide: fedpkg new-sources -> update .spec -> fedpkg mockbuild -> fedpkg push && fedpkg build\n";
