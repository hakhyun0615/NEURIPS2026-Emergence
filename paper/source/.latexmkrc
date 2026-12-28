ensure_path('TEXINPUTS', './style');
$out_dir = 'build';
# Run even when the PDF appears up to date. A normal build never rewrites the lock.
system('python3', '-B', 'tools/verify_numbers.py') == 0
    or die "Numerical review check failed. See verify_numbers.py.\n";
