import scipy.optimize as opt
print('has _isotonic_regression', hasattr(opt, '_isotonic_regression'))
print('has isotonic_regression', hasattr(opt, 'isotonic_regression'))
if hasattr(opt, '_isotonic_regression'):
    opt.isotonic_regression = opt._isotonic_regression
    print('patched ok')
