#!/usr/bin/env node
// Attribute native device kernels and HIP calls to their submitting ROCTx scopes.
const fs = require('node:fs');
const path = require('node:path');
const { csvRows } = require('./summarize_staged_runtime.cjs');

function readDomain(directory, domain, columns) {
    const suffix = `_${domain}_trace.csv`;
    const files = fs.readdirSync(directory, { recursive: true }).filter(file => file.endsWith(suffix));
    if (files.length !== 1) throw new Error(`Expected one ${domain} trace, found ${files.length}`);
    return csvRows(path.join(directory, files[0]), columns);
}

function contains(scope, time) {
    return scope.start <= time && time < scope.end;
}

function emptyCounts() {
    return { kernels: 0, named_copy_kernels: 0, device_to_host_reads: 0, graph_launches: 0 };
}

function summarize(directory) {
    const common = ['Correlation_Id', 'Start_Timestamp', 'End_Timestamp'];
    const markers = readDomain(directory, 'marker_api', ['Domain', 'Function', ...common]);
    const kernels = readDomain(directory, 'kernel', ['Kernel_Name', ...common]);
    let apis;
    try {
        apis = readDomain(directory, 'hip_runtime_api', ['Function', ...common]);
    } catch (error) {
        if (!error.message.startsWith('Expected one hip_runtime_api trace, found 0')) throw error;
        apis = readDomain(directory, 'hip_api', ['Function', ...common]);
    }
    const ranges = markers.filter(row => row.Domain === 'MARKER_CORE_RANGE_API').map(row => ({
        name: row.Function, start: Number(row.Start_Timestamp), end: Number(row.End_Timestamp),
    }));
    const prefix = 'ninjax.warmed_invocation.';
    const standalone = 'ninjax.damage_replay.';
    const windows = ranges.filter(row => row.name.startsWith(prefix) || row.name.startsWith(standalone))
        .sort((a, b) => a.start - b.start);
    if (!windows.length) throw new Error('No named staged or damage replay windows found');
    if (windows.some((window, index) => index && window.start < windows[index - 1].end)) {
        throw new Error('Overlapping variant windows are ambiguous');
    }
    const stages = ranges.filter(row => row.name.startsWith('ninjax.stage.'));
    const result = { variants: {}, attribution: { unmatched_kernels: 0, unmatched_kernels_in_windows: 0 } };
    for (const window of windows) {
        const direct = window.name.startsWith(standalone);
        window.variant = window.name.slice((direct ? standalone : prefix).length);
        window.scopes = direct ? [{ ...window, stage: 'damage' }] : stages
            .filter(stage => stage.start >= window.start && stage.end <= window.end)
            .sort((a, b) => a.start - b.start)
            .map(stage => ({ ...stage, stage: stage.name.slice('ninjax.stage.'.length) }));
        const variant = result.variants[window.variant] ??= { windows: 0, stages: {}, occurrences: {} };
        variant.windows++;
        const occurrences = {};
        for (const scope of window.scopes) {
            scope.variant = variant;
            scope.number = occurrences[scope.stage] = (occurrences[scope.stage] ?? 0) + 1;
            variant.stages[scope.stage] ??= emptyCounts();
            variant.occurrences[`${scope.stage}.${scope.number}`] ??= emptyCounts();
        }
        window.outside = { variant, stage: 'outside_stage', number: 1 };
        variant.stages.outside_stage ??= emptyCounts();
        variant.occurrences['outside_stage.1'] ??= emptyCounts();
    }
    function record(scope, field) {
        scope.variant.stages[scope.stage][field]++;
        scope.variant.occurrences[`${scope.stage}.${scope.number}`][field]++;
    }
    const correlations = new Map();
    for (const row of apis) {
        const time = Number(row.Start_Timestamp);
        const window = windows.find(item => contains(item, time));
        if (!window) continue;
        const scope = window.scopes.find(item => contains(item, time)) ?? window.outside;
        if (correlations.has(row.Correlation_Id)) throw new Error(`Duplicate HIP correlation ${row.Correlation_Id}`);
        correlations.set(row.Correlation_Id, scope);
        if (/^hipMemcpyDtoH(?:Async)?$/.test(row.Function)) record(scope, 'device_to_host_reads');
        if (/^hipGraphLaunch$/.test(row.Function)) record(scope, 'graph_launches');
    }
    for (const row of kernels) {
        const scope = correlations.get(row.Correlation_Id);
        if (!scope) {
            result.attribution.unmatched_kernels++;
            if (windows.some(window => contains(window, Number(row.Start_Timestamp)))) {
                result.attribution.unmatched_kernels_in_windows++;
            }
            continue;
        }
        record(scope, 'kernels');
        if (/^(?:__amd_rocclr_copy(?:Buffer|Image)|\w*copyBuffer\b)/i.test(row.Kernel_Name)) {
            record(scope, 'named_copy_kernels');
        }
    }
    result.method = 'HIP call start determines the enclosing variant and stage. Kernels use correlation IDs; unmatched kernels are reported separately. D2H reads and graph launches count HIP calls.';
    return result;
}

if (require.main === module) {
    try {
        if (process.argv.length !== 3) throw new Error('Usage: node tools/profiling/summarize_dispatch_counts.cjs <rocprofv3-csv-dir>');
        console.log(JSON.stringify(summarize(process.argv[2]), null, 2));
    } catch (error) {
        console.error(error.message);
        process.exitCode = 1;
    }
}

module.exports = { summarize };
