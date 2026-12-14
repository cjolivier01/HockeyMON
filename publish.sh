#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

filter=${1-"//..."}

# Publish all Python wheels: the targets of the wheel_publish rule. py_wheel
# now also makes a `.dist` target with a `wheel` attribute, which cannot be run.
targets=$(bazel query 'kind("wheel_publish rule", '$filter')' 2> /dev/null)

echo -e "\nPublishing wheels for the following targets:\n${targets}\n"

for target in $targets
do
    bazel run $target
done
