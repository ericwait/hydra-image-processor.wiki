# Roadmap
This page provides a roadmap for creating the necessary tests to significantly improve the maintainability and confidence in the Hydra Image Processing (HIP) library. Most testing is currently done manually, including snapshot comparisons (see [Testing](https://www.hydraimageprocessor.com/testing)). However, the descriptions below highlight a significant number of testing protocols which can be automated through the use of a continuous integration system.

Moving forward, the authors intend to incorporate these testing protocols into the HIP library. In addition we intend to provide examples for filter creators to add such tests to their code submissions as well.

# Filter Testing
The set of image processing operations within HIP represents much of the complexity in the library. Adding new filters is also the main extension point within HIP. So it is of utmost importance that the individual image processing routines be tested. Below we detail methods for testing linear and non-linear filters.

The authors will implement the tests described for the majority of the filters already in HIP. This should provide a useful set of examples and testing protocols for filter creators

## Linear Filters
Linear time-invariant (LTI) filters are _completely_ determined by their impulse response. In the case of digital image filters, this means that a linear filter applied to a Kronecker delta function, will output the filter kernel, which is a complete description of the LTI filter (excluding quantization effects).

In practice this is provides a simple unit test that can be applied to any LTI filter kernel in HIP. For example, applying the `HIP.Gaussian` filter to an appropriately sized Kronecker delta image will return a Gaussian kernel image, which can be directly compared with the expected kernel.

## Non-linear Filters (and Misc. Image Processing)
Non-linear filters must use custom unit tests, however in many cases similar filters may exist in MATLAB or Python. For example, both MATLAB and SciPy support median filter constructs. In such cases, a small library of known input/output combinations can be added to the testing branch along with a simple comparison script. In other cases a custom unit test will be created.

# HIP Framework Testing
## GPU Passthrough Tests
The [`HIP.IdentityFilter`](https://github.com/ericwait/hydra-image-processor/blob/master/src/c/ScriptCmds/Commands/ScrCmdIdentityFilter.h) command is used to test overall data handling in the HIP framework. The identity filter should always return exactly the same output as the input. The implementation of [`HIP.IdentityFilter`](https://github.com/ericwait/hydra-image-processor/blob/master/src/c/ScriptCmds/Commands/ScrCmdIdentityFilter.h) passes the input through the HIP script interface down to the GPU, does a direct copy of input to output buffers on the GPU, and passes the output back to the script interface. By passing data through the entire HIP pipeline [`HIP.IdentityFilter`](https://github.com/ericwait/hydra-image-processor/blob/master/src/c/ScriptCmds/Commands/ScrCmdIdentityFilter.h) provides a useful verification of the standard HIP data processing pipeline, decoupled from individual filtering or image processing actions. These tests can help to identify general issues in the HIP framework.

Currently, testing using [`HIP.IdentityFilter`](https://github.com/ericwait/hydra-image-processor/blob/master/src/c/ScriptCmds/Commands/ScrCmdIdentityFilter.h) is done manually, however the authors plan to integrate this and other framework unit tests into a CI/CD system to assist in maintaining the HIP library.

## Chunking Tests
Along with individual [filter testing](#filter-testing), the chunking component can also be unit tested across multiple filter actions. The chunking framework is currently manually tested in many scenarios. However, we also plan to add a set of scripted unit tests that compare chunked and non-chunked filter output on the same input, as well. This test will help with maintaining the HIP framework as well as providing a method to verify chunking functionality on new filters.
