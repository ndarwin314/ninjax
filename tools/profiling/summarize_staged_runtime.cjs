#!/usr/bin/env node
// Attribute elapsed time in warmed JAX or ROCprofiler windows. Use the separate,
// unprofiled benchmark for throughput and latency because tracing adds overhead.
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const { parseArgs } = require('node:util');

const GPU_CATEGORIES = ['compute_kernel', 'copy_kernel', 'explicit_transfer', 'other_device_event'];
const STAGE_PREFIX = 'ninjax.stage.';
const INVOCATION_SCOPES = ['stage_submission', 'result_wait'];
const HOST_SCOPES = [...INVOCATION_SCOPES, 'pjrt_execute', 'wait_or_sync', 'graph_update', 'graph_launch', 'kernel_launch', 'copy_api'];
const ROCPROF_SUFFIX = /_(marker_api|kernel|memory_copy|hip_api|hip_runtime_api)_trace\.csv$/;

function csvRows(file, columns) {
    const source = fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, '');
    const rows = [];
    let row = [];
    let value = '';
    let quoted = false;
    let quoteClosed = false;
    function finishField() {
        row.push(value);
        value = '';
        quoteClosed = false;
    }
    function finishRow() {
        finishField();
        if (row.length !== 1 || row[0] !== '') rows.push(row);
        row = [];
    }
    for (let i = 0; i < source.length; i++) {
        const char = source[i];
        if (quoted) {
            if (char === '"' && source[i + 1] === '"') {
                value += '"';
                i++;
            } else if (char === '"') {
                quoted = false;
                quoteClosed = true;
            } else {
                value += char;
            }
        } else if (char === ',') {
            finishField();
        } else if (char === '\n' || char === '\r') {
            finishRow();
            if (char === '\r' && source[i + 1] === '\n') i++;
        } else if (char === '"' && value === '' && !quoteClosed) {
            quoted = true;
        } else if (quoteClosed || char === '"') {
            throw new Error(`Unexpected content in quoted field of ${file}`);
        } else {
            value += char;
        }
    }
    if (quoted) throw new Error(`Unclosed quoted field in ${file}`);
    if (row.length || value || quoteClosed) finishRow();
    const [header, ...records] = rows;
    if (!header || columns.some(column => !header.includes(column))) {
        throw new Error(`Expected ${columns.join(', ')} columns in ${file}`);
    }
    return records.map((record, i) => {
        if (record.length !== header.length) throw new Error(`Unexpected number of fields in record ${i + 2} of ${file}`);
        return Object.fromEntries(header.map((column, j) => [column, record[j]]));
    });
}

function readRocprof(input, files) {
    const groups = new Set(files.map(file => file.replace(ROCPROF_SUFFIX, '')));
    if (groups.size !== 1) throw new Error(`Expected one ROCprofiler process in ${input}, found ${groups.size}.`);
    const [prefix] = groups;
    const readDomain = (domain, ...columns) => {
        const file = `${prefix}_${domain}_trace.csv`;
        if (!files.includes(file)) return null;
        return csvRows(path.join(input, file), [...columns, 'Start_Timestamp', 'End_Timestamp']);
    };
    const markers = readDomain('marker_api', 'Domain', 'Function', 'Process_Id');
    const ranges = markers?.filter(row => row.Domain === 'MARKER_CORE_RANGE_API');
    if (!ranges?.length || new Set(markers.map(row => row.Process_Id)).size !== 1) {
        throw new Error(`Expected one ROCprofiler marker trace with ROCTx ranges in ${input}.`);
    }
    const kernelRows = readDomain('kernel', 'Kernel_Name');
    const copyRows = readDomain('memory_copy', 'Direction');
    const hipRows = readDomain('hip_runtime_api', 'Function', 'Process_Id')
        ?? readDomain('hip_api', 'Function', 'Process_Id');
    if (hipRows?.some(row => row.Process_Id !== markers[0].Process_Id)) {
        throw new Error(`HIP API and ROCTx records in ${input} have different process IDs.`);
    }
    const origin = BigInt(ranges[0].Start_Timestamp);
    const hostPid = 'host';
    const gpuPid = 'device';
    function timing(row, name, pid, args) {
        const start = BigInt(row.Start_Timestamp);
        const end = BigInt(row.End_Timestamp);
        return { ph: 'X', name, pid, ts: Number(start - origin) / 1000, dur: Number(end - start) / 1000, args };
    }
    const records = [
        { ph: 'M', name: 'process_name', pid: hostPid, args: { name: '/host:CPU' } },
        { ph: 'M', name: 'process_name', pid: gpuPid, args: { name: '/device:GPU:all' } },
        ...ranges.map(row => timing(row, row.Function, hostPid)),
        ...(kernelRows ?? []).map(row => timing(row, row.Kernel_Name, gpuPid, { kernel_details: true })),
        ...(copyRows ?? []).filter(row => row.Direction !== 'MEMORY_COPY_HOST_TO_HOST')
            .map(row => timing(row, 'memory copy', gpuPid, { copy_kind: row.Direction })),
        ...(hipRows ?? []).map(row => timing(row, row.Function, hostPid)),
    ];
    return {
        file: input,
        events: records,
        instrumentation: {
            format: 'rocprofv3_csv',
            device_kernel_source: kernelRows === null ? 'missing_kernel_csv' : 'rocprof_kernel_csv',
            device_transfer_source: copyRows === null ? 'missing_memory_copy_csv' : 'rocprof_memory_copy_csv',
            host_scope_source: hipRows === null ? 'roctx_ranges' : 'roctx_ranges_and_hip_api_csv',
        },
    };
}

function readTrace(input) {
    const directory = fs.statSync(input).isDirectory();
    const contents = directory ? fs.readdirSync(input, { recursive: true }) : [];
    const candidates = directory ? contents.filter(name => /(^|\/)perfetto_trace\.json(?:\.gz)?$/.test(name)) : [input];
    const rocprofFiles = contents.filter(name => ROCPROF_SUFFIX.test(name));
    if (rocprofFiles.length) {
        if (candidates.length) throw new Error('Both Perfetto and ROCprofiler files found. Pass one profile at a time.');
        return readRocprof(input, rocprofFiles);
    }
    if (candidates.length !== 1) {
        throw new Error(`Expected one Perfetto file in ${input}, found ${candidates.length}. Pass the exact file path.`);
    }
    const file = directory ? path.join(input, candidates[0]) : input;
    const bytes = fs.readFileSync(file);
    const trace = JSON.parse(file.endsWith('.gz') ? zlib.gunzipSync(bytes) : bytes);
    if (!Array.isArray(trace.traceEvents)) {
        throw new Error('Expected a Perfetto traceEvents array.');
    }
    return { file, events: trace.traceEvents, instrumentation: {
        format: 'perfetto_json',
        device_kernel_source: 'perfetto_device_track',
        device_transfer_source: 'perfetto_device_track',
        host_scope_source: 'perfetto_host_track',
    } };
}

function transferDirection(event) {
    const details = [event.name, event.args?.copy_kind, event.args?.memcpy_details]
        .filter(Boolean).join(' ').toLowerCase();
    if (/(?:h2d|htod|host[ _-]*to[ _-]*device)/.test(details)) return 'host_to_device';
    if (/(?:d2h|dtoh|device[ _-]*to[ _-]*host)/.test(details)) return 'device_to_host';
    if (/(?:p2p|peer[ _-]*to[ _-]*peer)/.test(details)) return 'peer_to_peer';
    if (/(?:d2d|dtod|device[ _-]*to[ _-]*device)/.test(details)) return 'device_to_device';
    return 'unknown';
}

function gpuCategory(event) {
    if (event.args?.kernel_details || /\.kd$/.test(event.name)) {
        // Explicitly named buffer-copy kernels. Fusions and gathers can also
        // move bytes, but their names alone do not distinguish copy and compute.
        return /(?:^__amd_rocclr_copy(?:Buffer|Image)|^\w*copyBuffer\b)/i.test(event.name)
            ? 'copy_kernel' : 'compute_kernel';
    }
    if (/memcpy|memcopy|memory[ _-]copy/i.test(event.name) || event.args?.memcpy_details) {
        return 'explicit_transfer';
    }
    return 'other_device_event';
}

function hostScope(event) {
    const name = event.name;
    if (name.startsWith(STAGE_PREFIX)) return 'stage_submission';
    if (name === 'ninjax.result_wait') return 'result_wait';
    if (/^(?:(?:PjRtCApiLoadedExecutable|PjRtLoadedExecutable)::Execute\b|PJRT_LoadedExecutable_Execute$)/.test(name)) return 'pjrt_execute';
    if (/^LocalDeviceState::WaitFor$|^.*::BlockHostUntilDone$|^(?:hip|cu)(?:Stream|Event|Device|Ctx)Synchronize$/.test(name)) return 'wait_or_sync';
    if (/^command_buffer::update$|^(?:hip|cu)GraphExecUpdate$/.test(name)) return 'graph_update';
    if (/^(?:hip|cu)GraphLaunch$/.test(name)) return 'graph_launch';
    if (/^(?:hip|cu)(?:Module)?Launch(?:Cooperative)?Kernel/.test(name)) return 'kernel_launch';
    if (/^(?:hip|cu)Memcpy/.test(name)) return 'copy_api';
    return undefined;
}

function summarizeIntervals(points, wall, categories, hostScopePoints) {
    const covered = Object.fromEntries(categories.map(name => [name, 0]));
    const exclusive = { ...covered, overlap_between_categories: 0, no_activity: 0 };
    const active = Object.fromEntries(categories.map(name => [name, 0]));
    if (hostScopePoints) {
        for (const scope of INVOCATION_SCOPES) active[scope] = 0;
        points = points.concat(hostScopePoints);
    }
    const gapCoverage = { during_stage_submission: 0, during_result_wait: 0, during_both: 0, outside_host_scopes: 0 };
    points.sort((a, b) => a.time - b.time);
    let cursor = 0;
    function addDuration(time) {
        const duration = time - cursor;
        if (duration <= 0) return;
        const present = categories.filter(name => active[name] > 0);
        for (const name of present) covered[name] += duration;
        const category = present.length > 1 ? 'overlap_between_categories' : (present[0] ?? 'no_activity');
        exclusive[category] += duration;
        if (hostScopePoints && category === 'no_activity') {
            const submitting = active.stage_submission > 0;
            const waiting = active.result_wait > 0;
            if (submitting && waiting) gapCoverage.during_both += duration;
            else if (submitting) gapCoverage.during_stage_submission += duration;
            else if (waiting) gapCoverage.during_result_wait += duration;
            else gapCoverage.outside_host_scopes += duration;
        }
        cursor = time;
    }
    for (const { time, category, delta } of points) {
        addDuration(time);
        active[category] += delta;
    }
    addDuration(wall);
    return hostScopePoints ? { covered, exclusive, gapCoverage } : { covered };
}

function addEvent(event, window, category, points, counts) {
    const start = Math.max(event.ts, window.ts) - window.ts;
    const stop = Math.min(event.ts + event.dur, window.ts + window.dur) - window.ts;
    if (stop <= start) return false;
    points.push({ time: start, category, delta: 1 }, { time: stop, category, delta: -1 });
    counts[category] = (counts[category] ?? 0) + 1;
    return true;
}

function addCounts(into, counts) {
    for (const [name, count] of Object.entries(counts)) into[name] = (into[name] ?? 0) + count;
}

function durations(values, denominator) {
    return Object.fromEntries(Object.entries(values).map(([name, usec]) => [name, {
        ms: usec / 1000, percent_of_window: 100 * usec / denominator,
    }]));
}

function summarize(file, events, annotation, instrumentation) {
    const processes = new Map(events.filter(event => event.ph === 'M' && event.name === 'process_name')
        .map(event => [event.pid, event.args.name]));
    const gpuProcesses = [...processes].filter(([, name]) => /^\/device:GPU:/i.test(name));
    const gpuPids = new Set(gpuProcesses.map(([pid]) => pid));
    // XProf can add derived XLA summaries under the device process. Their
    // spans contain launch and scheduling gaps rather than GPU activity.
    const derivedTracks = new Set(events.filter(event => event.ph === 'M'
        && event.name === 'thread_name' && gpuPids.has(event.pid)
        && / - from #\d+$/.test(event.args?.name ?? ''))
        .map(event => `${event.pid}:${event.tid}`));
    const timed = events.filter(event => event.ph === 'X' && Number.isFinite(event.dur)
        && event.dur > 0 && Number.isFinite(event.ts));
    const windows = timed.filter(event => event.name === annotation).sort((a, b) => a.ts - b.ts);
    if (windows.length === 0) throw new Error(`No timed ${annotation} events found.`);
    if (windows.some((window, i) => i && window.ts < windows[i - 1].ts + windows[i - 1].dur)) {
        throw new Error(`Overlapping ${annotation} events make aggregate wall time ambiguous.`);
    }
    const deviceEvents = timed.filter(event => gpuPids.has(event.pid)
        && !derivedTracks.has(`${event.pid}:${event.tid}`))
        .map(event => ({ event, category: gpuCategory(event) }));
    const hostEvents = timed.filter(event => !gpuPids.has(event.pid))
        .map(event => ({ event, category: hostScope(event) })).filter(row => row.category);
    const perWindow = windows.map(window => {
        const gpuPoints = [];
        const hostPoints = [];
        const stagePoints = [];
        const transferPoints = [];
        const deviceCounts = Object.fromEntries(GPU_CATEGORIES.map(name => [name, 0]));
        const hostCounts = Object.fromEntries(HOST_SCOPES.map(name => [name, 0]));
        const stageCounts = {};
        const deviceTransferDirections = {};
        const hostCopyDirections = {};
        for (const { event, category } of deviceEvents) {
            if (addEvent(event, window, category, gpuPoints, deviceCounts) && category === 'explicit_transfer') {
                addEvent(event, window, transferDirection(event), transferPoints, deviceTransferDirections);
            }
        }
        for (const { event, category } of hostEvents) {
            if (!addEvent(event, window, category, hostPoints, hostCounts)) continue;
            if (category === 'copy_api') {
                addCounts(hostCopyDirections, { [transferDirection(event)]: 1 });
            } else if (category === 'stage_submission') {
                addEvent(event, window, event.name.slice(STAGE_PREFIX.length), stagePoints, stageCounts);
            }
        }
        const hostScopePoints = hostPoints.filter(point => INVOCATION_SCOPES.includes(point.category));
        const gpu = summarizeIntervals(gpuPoints, window.dur, GPU_CATEGORIES, hostScopePoints);
        const host = summarizeIntervals(hostPoints, window.dur, HOST_SCOPES);
        const stages = summarizeIntervals(stagePoints, window.dur, Object.keys(stageCounts));
        const transfer = summarizeIntervals(transferPoints, window.dur, Object.keys(deviceTransferDirections));
        return { wall: window.dur, gpu, host, stages, transfer, deviceCounts, hostCounts, stageCounts,
            deviceTransferDirections, hostCopyDirections };
    });
    const sum = { wall: 0, gpu: { covered: {}, exclusive: {}, gapCoverage: {} }, host: { covered: {} },
        stages: { covered: {} }, transfer: { covered: {} }, deviceCounts: {}, hostCounts: {}, stageCounts: {},
        deviceTransferDirections: {}, hostCopyDirections: {} };
    for (const sample of perWindow) {
        sum.wall += sample.wall;
        addCounts(sum.gpu.covered, sample.gpu.covered);
        addCounts(sum.gpu.exclusive, sample.gpu.exclusive);
        addCounts(sum.gpu.gapCoverage, sample.gpu.gapCoverage);
        addCounts(sum.host.covered, sample.host.covered);
        addCounts(sum.stages.covered, sample.stages.covered);
        addCounts(sum.transfer.covered, sample.transfer.covered);
        addCounts(sum.deviceCounts, sample.deviceCounts);
        addCounts(sum.hostCounts, sample.hostCounts);
        addCounts(sum.stageCounts, sample.stageCounts);
        addCounts(sum.deviceTransferDirections, sample.deviceTransferDirections);
        addCounts(sum.hostCopyDirections, sample.hostCopyDirections);
    }

    function format(sample) {
        const stageCoverage = durations(sample.stages.covered, sample.wall);
        return {
            window_ms: sample.wall / 1000,
            device_exclusive: gpuProcesses.length ? durations(sample.gpu.exclusive, sample.wall) : null,
            device_gaps_by_host_scope: gpuProcesses.length ? durations(sample.gpu.gapCoverage, sample.wall) : null,
            device_category_coverage: gpuProcesses.length ? durations(sample.gpu.covered, sample.wall) : null,
            device_event_counts: sample.deviceCounts,
            device_transfer_counts_by_direction: sample.deviceTransferDirections,
            device_transfer_coverage_by_direction: durations(sample.transfer.covered, sample.wall),
            host_scope_coverage: durations(sample.host.covered, sample.wall),
            host_scope_counts: sample.hostCounts,
            host_stage_submissions: Object.fromEntries(Object.entries(stageCoverage).map(([name, coverage]) =>
                [name, { count: sample.stageCounts[name], ...coverage }])),
            host_copy_api_counts_by_direction: sample.hostCopyDirections,
        };
    }

    return {
        trace: file,
        instrumentation,
        annotation,
        annotated_windows: windows.length,
        gpu_processes: gpuProcesses.map(([, name]) => name),
        interpretation: {
            denominator: 'Sum of synchronized, profiled invocation windows. Runtime without tracing is measured separately.',
            device_exclusive: 'Union of device trace intervals clipped to each window. Simultaneous categories use an overlap bucket. No activity means no recorded device event.',
            device_gaps_by_host_scope: 'Breakdown of the no-activity bucket by overlap with stage submission and final wait markers. Percentages use the full invocation wall time. Outside host scopes includes traces without these markers.',
            compute_kernel: 'Device kernel intervals excluding explicitly named copy-buffer kernels. Fused memory operations may contribute.',
            explicit_transfer: 'DMA-style transfers recorded by the selected profiler. A zero count can reflect missing copy instrumentation or incomplete tracing. Host copy API counts are shown separately.',
            host_scope_coverage: 'Selected host trace scopes, merged within each scope. They can overlap with one another and with GPU work. PJRT execute includes possible blocking and does not measure CPU busy time.',
            host_stage_submissions: 'Merged host stage annotation intervals and invocation counts per stage. A stage annotation can include blocking inside the executable call.',
        },
        aggregate: format(sum),
        windows: perWindow.map(format),
    };
}

function main() {
    const { positionals, values } = parseArgs({ allowPositionals: true, options: {
        annotation: { type: 'string', default: 'ninjax.warmed_invocation' }, help: { type: 'boolean' },
    } });
    if (values.help || positionals.length !== 1) {
        console.error('Usage: node tools/profiling/summarize_staged_runtime.cjs <Perfetto-file|Perfetto-dir|rocprofv3-csv-dir> [--annotation NAME]');
        return values.help ? 0 : 2;
    }
    const { file, events, instrumentation } = readTrace(positionals[0]);
    console.log(JSON.stringify(summarize(file, events, values.annotation, instrumentation), null, 2));
    return 0;
}

if (require.main === module) {
    try {
        process.exitCode = main();
    } catch (error) {
        console.error(error.message);
        process.exitCode = 1;
    }
}

module.exports = { csvRows, readTrace, summarize };
