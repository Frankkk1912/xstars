const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const sources = ["service-client.js", "spreadsheet.js", "main.js"].map((file) =>
  fs.readFileSync(path.join(__dirname, "..", file), "utf8"),
);

function jsonResponse(body, ok = true, status = 200) {
  return {
    ok,
    status,
    text: async () => JSON.stringify(body),
  };
}

function loadAddin(fetchHandler, application) {
  const alerts = [];
  const fetchCalls = [];
  const context = {
    AbortController,
    URL,
    setTimeout,
    window: {
      Application: application,
      XSTARS_WPS_CONFIG: {
        port: 3892,
        token: "m".repeat(43),
        healthRetries: 1,
      },
      alert: (message) => alerts.push(message),
      fetch: async (url, init) => {
        fetchCalls.push({ url, init });
        return await fetchHandler(url, init);
      },
    },
  };
  vm.createContext(context);
  for (const source of sources) {
    vm.runInContext(source, context);
  }
  return { alerts, context, fetchCalls };
}

function makeHost() {
  const tableWrites = [];
  const pictures = [];
  const sheet = {
    Name: "Data",
    Parent: { Name: "Book1.xlsx" },
    Range: (address) => {
      if (address === "D5") {
        return { Left: 400, Top: 200 };
      }
      return {
        Resize: (rows, columns) => {
          const target = {
            set Value2(value) {
              tableWrites.push({ address, rows, columns, value });
            },
          };
          return target;
        },
      };
    },
    Shapes: {
      AddPicture: (...args) => {
        const picture = { Name: "Picture 1" };
        pictures.push({ args, picture });
        return picture;
      },
    },
  };
  const application = {
    ActiveSheet: sheet,
    Selection: {
      Address: () => "$A$1:$B$3",
      Areas: { Count: 1 },
      Rows: { Count: 3 },
      Columns: { Count: 2 },
      Value2: [
        ["Control", "Treatment"],
        [1, 2],
        [3, 4],
      ],
    },
    StatusBar: false,
  };
  return { application, pictures, tableWrites };
}

test("Run and Quick Run serialize selection, call the broker, and execute WritebackPlan", async () => {
  const commands = [];
  const host = makeHost();
  const { context, fetchCalls } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({
        ok: true,
        service: "xstars-wps-service",
        port: 3892,
      });
    }
    const request = JSON.parse(init.body);
    commands.push(request.command);
    return jsonResponse({
      version: "1.0",
      ok: true,
      command: request.command,
      writebackPlan: {
        version: "1.0",
        tables: [{ startCell: "D2", values: [["mean"], [2.5]] }],
        images: [{
          anchorCell: "D5",
          name: `XSTARS_${request.command}`,
          artifact: { path: "C:\\Temp\\chart.png" },
          width: 300,
          height: 180,
        }],
        statusMessage: `XSTARS: ${request.command} complete`,
      },
    });
  }, host.application);

  const runResult = await context.window.XstarsWpsAddin.runCommand("run");
  const quickResult = await context.window.XstarsWpsAddin.runCommand("run_quick");

  assert.equal(runResult.selection.sheet, "Data");
  assert.equal(quickResult.selection.address, "$A$1:$B$3");
  assert.deepEqual(commands, ["run", "run_quick"]);
  assert.deepEqual(host.tableWrites.map((item) => item.address), ["D2", "D2"]);
  assert.equal(host.pictures[0].picture.Name, "XSTARS_run");
  assert.equal(host.pictures[1].picture.Name, "XSTARS_run_quick");
  assert.equal(host.application.StatusBar, "XSTARS: run_quick complete");
  assert.equal(fetchCalls.filter((call) => call.url.endsWith("/health")).length, 1);
  const commandRequest = JSON.parse(
    fetchCalls.find((call) => call.url.endsWith("/command")).init.body,
  );
  assert.deepEqual(commandRequest.selection, {
    version: "1.0",
    values: [
      ["Control", "Treatment"],
      [1, 2],
      [3, 4],
    ],
    address: "$A$1:$B$3",
    sheet: "Data",
    workbook: "Book1.xlsx",
  });
});

test("an async command refuses writeback after ActiveSheet changes", async () => {
  const host = makeHost();
  let resolveCommand;
  let commandStarted;
  const started = new Promise((resolve) => {
    commandStarted = resolve;
  });
  const pending = new Promise((resolve) => {
    resolveCommand = resolve;
  });
  const { context, alerts } = loadAddin((url) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    commandStarted();
    return pending;
  }, host.application);

  const request = context.window.XstarsWpsAddin.runCommand("run_quick");
  await started;
  const wrongSheetWrites = [];
  host.application.ActiveSheet = {
    Name: "Other",
    Range: (...args) => {
      wrongSheetWrites.push(args);
      return {};
    },
  };
  resolveCommand(jsonResponse({
    ok: true,
    writebackPlan: {
      version: "1.0",
      tables: [{ startCell: "D2", values: [[1]] }],
      images: [],
      statusMessage: "done",
    },
  }));

  const result = await request;

  assert.match(result.message, /请切回“Data”/);
  assert.deepEqual(wrongSheetWrites, []);
  assert.equal(host.tableWrites.length, 0);
  assert.equal(alerts.length, 1);
});

test("OnAction dispatches the approved Quick Run control asynchronously", async () => {
  const host = makeHost();
  let resolveCommand;
  const commandSeen = new Promise((resolve) => {
    resolveCommand = resolve;
  });
  const { context } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({
        ok: true,
        service: "xstars-wps-service",
        port: 3892,
      });
    }
    resolveCommand(JSON.parse(init.body).command);
    return jsonResponse({
      version: "1.0",
      ok: true,
      writebackPlan: {
        version: "1.0",
        tables: [],
        images: [],
        statusMessage: "XSTARS: Quick Run complete",
      },
    });
  }, host.application);

  assert.equal(context.window.OnAction({ Id: "xstarsQuickRun" }), true);
  assert.equal(await commandSeen, "run_quick");
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(host.application.StatusBar, "XSTARS: Quick Run complete");
});

test("Ribbon callbacks expose the approved controls and self-owned icon paths", () => {
  const host = makeHost();
  const { context } = loadAddin(
    () => jsonResponse({ ok: false }, false, 500),
    host.application,
  );
  const ribbon = { Invalidate: () => {} };

  assert.equal(context.window.OnAddinLoad(ribbon), true);
  assert.equal(host.application.ribbonUI, ribbon);
  assert.equal(context.window.OnAction({ Id: "unrelated" }), true);
  assert.equal(context.window.GetImage({ Id: "xstarsRun" }), "assets/run.svg");
  assert.equal(
    context.window.GetImage({ Id: "xstarsQuickRun" }),
    "assets/quick-run.svg",
  );
  const controls = JSON.parse(
    JSON.stringify(context.window.XstarsWpsAddin.CONTROL_COMMANDS),
  );
  assert.equal(controls.xstarsRun, "run");
  assert.equal(controls.xstarsQuickRun, "run_quick");
  assert.equal(controls.xstarsWB, "run_wb");
  assert.equal(controls.xstarsQPCR, "run_qpcr");
  assert.equal(controls.xstarsCCK8, "run_cck8");
  assert.equal(controls.xstarsELISA, "run_elisa");
  assert.equal(controls.xstarsBCA, "run_bca");
  assert.equal(controls.xstarsLDH, "run_ldh");
  assert.equal(controls.xstarsLuciferase, "run_luciferase");
  assert.equal(controls.xstarsMigration, "run_migration");
  assert.equal(controls.xstarsSuperPlot, "run_superplot");
  assert.equal(controls.xstarsSurvival, "run_survival");
  assert.equal(
    context.window.GetImage({ Id: "xstarsSuperPlot" }),
    "assets/superplot.svg",
  );
  assert.equal(
    context.window.GetImage({ Id: "xstarsMorePresetsMenu" }),
    "assets/more-presets.svg",
  );
  assert.equal(controls.xstarsTransform, "run_transform_only");
  assert.equal(controls.xstarsStandardCurve, "run_standard_curve");
  assert.equal(controls.xstarsExport, "run_export");
  assert.equal(controls.xstarsDataCheck, "run_data_check");
  assert.equal(context.window.GetImage({ Id: "xstarsDataCheck" }), "assets/data-check.svg");
  assert.equal(controls.xstarsStyleOpen, "run_set_style_open");
  assert.equal(controls.xstarsFrameOn, "run_set_frame_on");
  assert.equal(controls.xstarsSizeSlides, "run_set_size_slides");
  assert.equal(
    controls.xstarsFigurePaletteNPG,
    "run_set_figure_palette_nature",
  );
  assert.equal(controls.xstarsThemeNature, undefined);
  assert.equal(controls.xstarsResetSettings, "run_reset_settings");
});

test("ELISA uses two Type=8 InputBox ranges and sends both selections", async () => {
  const host = makeHost();
  const ranges = [
    {
      Address: () => "$A$1:$C$4",
      Rows: { Count: 4 },
      Columns: { Count: 3 },
      Value2: [[1, 10, 100], [0.1, 1, 10], [0.11, 1.1, 10.1], [0.09, 0.9, 9.9]],
      Worksheet: host.application.ActiveSheet,
    },
    {
      Address: () => "$E$1:$F$4",
      Rows: { Count: 4 },
      Columns: { Count: 2 },
      Value2: [["Control", "Treatment"], [0.2, 0.4], [0.21, 0.42], [0.19, 0.38]],
      Worksheet: host.application.ActiveSheet,
    },
  ];
  const inputTypes = [];
  host.application.InputBox = (...args) => {
    inputTypes.push(args[7]);
    return ranges.shift();
  };
  let commandBody;
  const { context } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    commandBody = JSON.parse(init.body);
    return jsonResponse({
      ok: true,
      writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "done" },
    });
  }, host.application);

  const result = await context.window.XstarsWpsAddin.runElisa();

  assert.equal(result.response.ok, true);
  assert.deepEqual(inputTypes, [8, 8]);
  assert.equal(commandBody.command, "run_elisa");
  assert.equal(commandBody.selection.address, "$A$1:$C$4");
  assert.equal(commandBody.sampleSelection.address, "$E$1:$F$4");
});

test("Standard Curve uses two Type=8 selections and sends samples for optional back-calculation", async () => {
  const host = makeHost();
  const ranges = [
    {
      Address: () => "$A$1:$C$3",
      Rows: { Count: 3 },
      Columns: { Count: 3 },
      Value2: [[1, 10, 100], [0.1, 1, 10], [0.11, 1.1, 10.1]],
      Worksheet: host.application.ActiveSheet,
    },
    {
      Address: () => "$E$1:$F$3",
      Rows: { Count: 3 },
      Columns: { Count: 2 },
      Value2: [["Control", "Treatment"], [0.2, 0.4], [0.3, 0.5]],
      Worksheet: host.application.ActiveSheet,
    },
  ];
  const inputTypes = [];
  host.application.InputBox = (...args) => {
    inputTypes.push(args[7]);
    return ranges.shift();
  };
  const commandBodies = [];
  const { context } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const body = JSON.parse(init.body);
    commandBodies.push(body);
    if (body.stage === "configure") {
      return jsonResponse({
        ok: true,
        continuation: { fitMethod: "linear", backCalculate: true },
        writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "configured" },
      });
    }
    return jsonResponse({
      ok: true,
      writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "done" },
    });
  }, host.application);

  const result = await context.window.XstarsWpsAddin.runStandardCurve();

  assert.equal(result.response.ok, true);
  assert.deepEqual(inputTypes, [8, 8]);
  assert.deepEqual(commandBodies.map((body) => body.stage), ["configure", "execute"]);
  assert.equal(commandBodies[1].command, "run_standard_curve");
  assert.equal(commandBodies[1].selection.address, "$A$1:$C$3");
  assert.equal(commandBodies[1].sampleSelection.address, "$E$1:$F$3");
  assert.deepEqual(commandBodies[1].curveOptions, {
    fitMethod: "linear",
    backCalculate: true,
  });
});

test("BCA runs the staged curve flow and passes the loading protocol through", async () => {
  const host = makeHost();
  const ranges = [
    {
      Address: () => "$A$1:$C$3",
      Rows: { Count: 3 },
      Columns: { Count: 3 },
      Value2: [[0, 0.5, 1], [0.1, 0.5, 0.9], [0.1, 0.5, 0.9]],
      Worksheet: host.application.ActiveSheet,
    },
    {
      Address: () => "$E$1:$F$3",
      Rows: { Count: 3 },
      Columns: { Count: 2 },
      Value2: [["Ctrl", "KO"], [0.58, 0.18], [0.58, 0.18]],
      Worksheet: host.application.ActiveSheet,
    },
  ];
  host.application.InputBox = () => ranges.shift();
  const protocol = { format: "xstars-protocol", version: 1, kind: "bca-loading", name: "X", settings: {} };
  const commandBodies = [];
  const { context } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const body = JSON.parse(init.body);
    commandBodies.push(body);
    if (body.stage === "configure") {
      return jsonResponse({
        ok: true,
        continuation: { fitMethod: "four_pl", backCalculate: true, loadingProtocol: protocol },
        writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "configured" },
      });
    }
    return jsonResponse({
      ok: true,
      writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "done" },
    });
  }, host.application);

  const result = await context.window.XstarsWpsAddin.runStandardCurve("run_bca");

  assert.equal(result.response.ok, true);
  assert.deepEqual(commandBodies.map((body) => body.command), ["run_bca", "run_bca"]);
  assert.deepEqual(commandBodies.map((body) => body.stage), ["configure", "execute"]);
  assert.deepEqual(JSON.parse(JSON.stringify(commandBodies[1].curveOptions.loadingProtocol)), protocol);
  assert.equal(commandBodies[1].sampleSelection.address, "$E$1:$F$3");
});

test("Standard Curve sample-selection cancellation sends no execute-stage request", async () => {
  const host = makeHost();
  let prompts = 0;
  host.application.InputBox = () => {
    prompts += 1;
    return prompts === 1
      ? {
          Address: () => "$A$1:$C$3",
          Rows: { Count: 3 },
          Columns: { Count: 3 },
          Value2: [[1, 10, 100], [0.1, 1, 10], [0.11, 1.1, 10.1]],
          Worksheet: host.application.ActiveSheet,
        }
      : false;
  };
  const stages = [];
  const { context } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const body = JSON.parse(init.body);
    stages.push(body.stage);
    return jsonResponse({
      ok: true,
      continuation: { fitMethod: "linear", backCalculate: true },
      writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "configured" },
    });
  }, host.application);

  const result = await context.window.XstarsWpsAddin.runStandardCurve();

  assert.deepEqual(JSON.parse(JSON.stringify(result)), {
    cancelled: true,
    stage: "sample",
  });
  assert.deepEqual(stages, ["configure"]);
});

test("Standard Curve skips the second InputBox when back-calculation is disabled", async () => {
  const host = makeHost();
  let prompts = 0;
  host.application.InputBox = () => {
    prompts += 1;
    return {
      Address: () => "$A$1:$C$3",
      Rows: { Count: 3 },
      Columns: { Count: 3 },
      Value2: [[1, 10, 100], [0.1, 1, 10], [0.11, 1.1, 10.1]],
      Worksheet: host.application.ActiveSheet,
    };
  };
  const bodies = [];
  const { context } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const body = JSON.parse(init.body);
    bodies.push(body);
    return body.stage === "configure"
      ? jsonResponse({
          ok: true,
          continuation: { fitMethod: "linear", backCalculate: false },
          writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "configured" },
        })
      : jsonResponse({
          ok: true,
          writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "done" },
        });
  }, host.application);

  const result = await context.window.XstarsWpsAddin.runStandardCurve();

  assert.equal(result.response.ok, true);
  assert.equal(prompts, 1);
  assert.equal(bodies[1].sampleSelection, undefined);
  assert.equal(bodies[1].curveOptions.backCalculate, false);
});

test("ELISA cancellation is friendly and sends no service request", async () => {
  const host = makeHost();
  host.application.InputBox = () => false;
  let requests = 0;
  const { context, alerts } = loadAddin(() => {
    requests += 1;
    throw new Error("network must not be called");
  }, host.application);

  const result = await context.window.XstarsWpsAddin.runElisa();

  assert.deepEqual(JSON.parse(JSON.stringify(result)), {
    cancelled: true,
    stage: "standard",
  });
  assert.equal(requests, 0);
  assert.deepEqual(alerts, []);
  assert.equal(host.application.StatusBar, "XSTARS: ELISA 已取消");
});

test("high-resolution export prefers pictureId and arbitrary Shapes use CopyPicture", async () => {
  const host = makeHost();
  let currentShape = { Name: "XSTARS_20260831_abcdef123456" };
  host.application.Selection = {
    ShapeRange: { Item: () => currentShape },
  };
  const prompts = ["png", "300", "tiff", "96"];
  host.application.InputBox = (...args) => {
    assert.equal(args[7], 2);
    return prompts.shift();
  };
  const bodies = [];
  const { context } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const body = JSON.parse(init.body);
    bodies.push(body);
    return jsonResponse({
      ok: true,
      export: { path: "C:\\Users\\test\\.xstars\\exports\\chart.png" },
      writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "exported" },
    });
  }, host.application);

  host.application.ActiveWorkbook = { Name: " renamed.xlsx " };
  await context.window.XstarsWpsAddin.runExport();
  let copied = 0;
  currentShape = {
    Name: "Picture 1",
    CopyPicture: (appearance, format) => {
      copied += 1;
      assert.deepEqual([appearance, format], [2, -4147]);
    },
  };
  await context.window.XstarsWpsAddin.runExport();

  assert.equal(bodies[0].export.pictureId, "XSTARS_20260831_abcdef123456");
  assert.equal(bodies[0].export.clipboard, false);
  // The workbook's current name goes along, for the exported figure's record.
  assert.equal(bodies[0].export.workbook, "renamed.xlsx");
  assert.equal(bodies[1].export.clipboard, true);
  assert.equal(bodies[1].export.format, "tiff");
  assert.equal(copied, 1);
});

test("selection and broker errors are shown without triggering real dialogs", async () => {
  const host = makeHost();
  host.application.Selection.Areas.Count = 2;
  const unavailable = loadAddin(
    () => {
      throw new Error("network must not be called");
    },
    host.application,
  );

  const selectionResult = await unavailable.context.window.XstarsWpsAddin.runCommand(
    "run_transform_only",
  );

  assert.match(selectionResult.message, /单个连续选区/);
  assert.deepEqual(unavailable.alerts, ["仅支持单个连续选区"]);

  const busyHost = makeHost();
  const busy = loadAddin((url) => {
    if (url.endsWith("/health")) {
      return jsonResponse({
        ok: true,
        service: "xstars-wps-service",
        port: 3892,
      });
    }
    return jsonResponse(
      { ok: false, error: { code: "BUSY", message: "busy" } },
      false,
      409,
    );
  }, busyHost.application);

  const busyResult = await busy.context.window.XstarsWpsAddin.runCommand("run");

  assert.equal(busyResult.error.code, "BUSY");
  assert.deepEqual(busy.alerts, [
    "XSTARS 正在处理另一个任务，请稍后重试。\n详情：busy",
  ]);
  assert.match(busyHost.application.StatusBar, /正在处理另一个任务/);
});

function emptyPlanResponse() {
  return jsonResponse({ ok: true, writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "done" } });
}

for (const command of [
  "run", "run_quick", "run_wb", "run_qpcr", "run_cck8",
  "run_ldh", "run_luciferase", "run_migration", "run_superplot", "run_survival",
]) {
  test(`${command} missing selection uses provisional preprompt and cancellation is clean`, async () => {
    const host = makeHost();
    const picked = host.application.Selection;
    host.application.Selection = null;
    let prompts = 0;
    host.application.InputBox = () => { prompts++; return picked; };
    let body;
    const { context, alerts } = loadAddin((url, init) => {
      if (url.endsWith("/health")) { return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 }); }
      body = JSON.parse(init.body);
      return emptyPlanResponse();
    }, host.application);
    const result = await context.window.XstarsWpsAddin.runCommand(command);
    assert.equal(result.response.ok, true);
    assert.equal(prompts, 1);
    assert.equal(body.selection.address, "$A$1:$B$3");
    assert.deepEqual(alerts, []);
    host.application.InputBox = () => false;
    const cancel = await context.window.XstarsWpsAddin.runCommand(command);
    assert.equal(cancel.cancelled, true);
    assert.deepEqual(alerts, []);
  });
}

for (const preselected of [false, true]) {
  test(`interactive mode supplements/reselects data (preselected=${preselected})`, async () => {
    const host = makeHost();
    const picked = host.application.Selection;
    if (!preselected) { host.application.Selection = null; }
    let finishCommand;
    let first = true;
    let prompts = 0;
    host.application.InputBox = () => { prompts++; return picked; };
    const { context, alerts, fetchCalls } = loadAddin(async (url, init) => {
      if (url.endsWith("/health")) { return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 }); }
      if (url.endsWith("/command")) { return new Promise((resolve) => { finishCommand = resolve; }); }
      if (init.method === "POST") {
        assert.equal(JSON.parse(init.body).selection.sheet, "Data");
        assert.equal(JSON.parse(init.body).selection.workbook, "Book1.xlsx");
        finishCommand(emptyPlanResponse());
        return jsonResponse({ ok: true });
      }
      if (first) {
        first = false;
        return jsonResponse({ ok: true, interaction: { id: "a".repeat(32), prompt: "Select" } });
      }
      return new Promise((_resolve, reject) => {
        init.signal.addEventListener("abort", () => { const error = new Error("abort"); error.name = "AbortError"; reject(error); });
      });
    }, host.application);
    context.window.XSTARS_WPS_CONFIG = { ...context.window.XSTARS_WPS_CONFIG, inDialogSelection: true };
    const result = await context.window.XstarsWpsAddin.runCommand("run");
    assert.equal(result.selection.address, "$A$1:$B$3");
    assert.equal(prompts, 1);
    const body = JSON.parse(fetchCalls.find((call) => call.url.endsWith("/command")).init.body);
    assert.equal(body.interactionEnabled, true);
    assert.equal(Boolean(body.selection), preselected);
    assert.deepEqual(alerts, []);
  });
}

test("old broker INVALID_SELECTION falls back to promptRange and retries with data", async () => {
  const host = makeHost();
  const picked = host.application.Selection;
  host.application.Selection = null;
  host.application.InputBox = () => picked;
  const bodies = [];
  const { context } = loadAddin(async (url, init) => {
    if (url.endsWith("/health")) { return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 }); }
    if (url.endsWith("/interaction")) {
      return new Promise((_resolve, reject) => { init.signal.addEventListener("abort", () => {
        const error = new Error("abort"); error.name = "AbortError"; reject(error);
      }); });
    }
    bodies.push(JSON.parse(init.body));
    if (bodies.length === 1) { return jsonResponse({ ok: false, error: { code: "INVALID_SELECTION" } }, false, 400); }
    return emptyPlanResponse();
  }, host.application);
  context.window.XSTARS_WPS_CONFIG = { ...context.window.XSTARS_WPS_CONFIG, inDialogSelection: true };
  const result = await context.window.XstarsWpsAddin.runCommand("run");
  assert.equal(result.response.ok, true);
  assert.equal(bodies.length, 2);
  assert.equal(bodies[0].selection, undefined);
  assert.equal(bodies[1].selection.sheet, "Data");
  assert.equal("interactionEnabled" in bodies[1], false);
});

test("ELISA with no current selection still uses both standard and sample prompts", async () => {
  const host = makeHost();
  const picked = host.application.Selection;
  host.application.Selection = null;
  let prompts = 0;
  host.application.InputBox = () => { prompts++; return picked; };
  let body;
  const { context, alerts } = loadAddin((url, init) => {
    if (url.endsWith("/health")) { return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 }); }
    body = JSON.parse(init.body);
    return emptyPlanResponse();
  }, host.application);
  const result = await context.window.XstarsWpsAddin.runElisa();
  assert.equal(result.response.ok, true);
  assert.equal(prompts, 2);
  assert.equal(body.selection.sheet, "Data");
  assert.equal(body.sampleSelection.sheet, "Data");
  assert.deepEqual(alerts, []);
});

for (const values of [[["A", "B"]], [[null, null], [null, ""]]]) {
  test("single row or all blank current cells trigger minimal supplementation", async () => {
    const host = makeHost();
    const picked = { ...host.application.Selection };
    host.application.Selection = { ...picked, Value2: values, Rows: { Count: values.length } };
    let prompts = 0;
    host.application.InputBox = () => { prompts++; return picked; };
    const { context } = loadAddin((url) => {
      if (url.endsWith("/health")) { return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 }); }
      return emptyPlanResponse();
    }, host.application);
    const result = await context.window.XstarsWpsAddin.runCommand("run_quick");
    assert.equal(result.response.ok, true);
    assert.equal(prompts, 1);
  });
}

for (const interactive of [false, true]) {
  test(`supplemented data restores workbook writeback guard (interactive=${interactive})`, async () => {
    const host = makeHost();
    const picked = host.application.Selection;
    host.application.Selection = null;
    host.application.InputBox = () => picked;
    let finishCommand;
    let first = true;
    const plan = { version: "1.0", tables: [{ startCell: "D2", values: [[1]] }], images: [] };
    const { context, alerts } = loadAddin(async (url, init) => {
      if (url.endsWith("/health")) { return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 }); }
      if (url.endsWith("/command")) {
        if (interactive) { return new Promise((resolve) => { finishCommand = resolve; }); }
        host.application.ActiveSheet.Parent.Name = "Other.xlsx";
        return jsonResponse({ ok: true, writebackPlan: plan });
      }
      if (init.method === "POST") {
        const body = JSON.parse(init.body);
        assert.equal(body.selection.workbook, "Book1.xlsx");
        host.application.ActiveSheet.Parent.Name = "Other.xlsx";
        finishCommand(jsonResponse({ ok: true, writebackPlan: plan }));
        return jsonResponse({ ok: true });
      }
      if (first) {
        first = false;
        return jsonResponse({ ok: true, interaction: { id: "a".repeat(32) } });
      }
      return new Promise((_resolve, reject) => init.signal.addEventListener("abort", () => {
        const error = new Error("abort"); error.name = "AbortError"; reject(error);
      }));
    }, host.application);
    context.window.XSTARS_WPS_CONFIG.inDialogSelection = interactive;
    const result = await context.window.XstarsWpsAddin.runCommand("run");
    assert.match(result.message, /活动工作簿已切换/);
    assert.equal(host.tableWrites.length, 0);
    assert.equal(alerts.length, 1);
  });
}

for (const command of ["run", "run_quick"]) {
  for (const values of [[["A", "B"]], [[null, ""], [null, " "]]]) {
    test(`${command} rejects prompted single row or all-empty data before sending a job`, async () => {
      const host = makeHost();
      const picked = { ...host.application.Selection, Value2: values, Rows: { Count: values.length } };
      host.application.Selection = null;
      host.application.InputBox = () => picked;
      const { context, fetchCalls } = loadAddin(() => { throw new Error("must not call broker"); }, host.application);
      const result = await context.window.XstarsWpsAddin.runCommand(command);
      assert.equal(result.error.code, "INVALID_SELECTION");
      assert.equal(fetchCalls.length, 0);
    });
  }
}

test("About button shows the service and add-in versions", async () => {
  const host = makeHost();
  const commands = [];
  const { context, alerts } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const request = JSON.parse(init.body);
    commands.push(request.command);
    return jsonResponse({
      version: "1.0",
      ok: true,
      command: request.command,
      writebackPlan: {
        version: "1.0",
        tables: [],
        images: [],
        statusMessage: "XSTARS v9.9.9 — offline WPS support",
      },
    });
  }, host.application);

  const result = await context.window.XstarsWpsAddin.runAbout();
  assert.ok(result.response);
  assert.deepEqual(commands, ["run_about"]);
  assert.equal(alerts.length, 1);
  assert.match(alerts[0], /^XSTARS v9\.9\.9 — offline WPS support\n/);
  const { ADDIN_VERSION } = context.window.XstarsWpsAddin;
  assert.match(alerts[0], new RegExp(`WPS 加载项 v${ADDIN_VERSION.replaceAll(".", "\\.")}`));
  assert.equal(context.window.XstarsWpsAddin.CONTROL_COMMANDS.xstarsAbout, "run_about");
});

test("About opens its own dialog page when WPS offers ShowDialog", async () => {
  const host = makeHost();
  const dialogs = [];
  host.application.ShowDialog = (...args) => dialogs.push(args);
  const { context, alerts } = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const request = JSON.parse(init.body);
    return jsonResponse({
      version: "1.0",
      ok: true,
      command: request.command,
      writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "XSTARS v9.9.9 — offline WPS support" },
    });
  }, host.application);
  context.window.location = { href: "http://127.0.0.1:3890/addin/index.html" };

  await context.window.XstarsWpsAddin.runAbout();
  assert.equal(alerts.length, 0);
  assert.equal(dialogs.length, 1);
  const url = new URL(dialogs[0][0]);
  assert.equal(url.pathname, "/addin/assets/about.html");
  assert.equal(url.searchParams.get("service"), "XSTARS v9.9.9 — offline WPS support");
  assert.equal(url.searchParams.get("addin"), context.window.XstarsWpsAddin.ADDIN_VERSION);
  assert.equal(dialogs[0][4], true);
});

test("ADDIN_VERSION matches package.json and the ribbon has an About button", () => {
  const { context } = loadAddin(() => jsonResponse({ ok: false }, false, 500), makeHost().application);
  const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "package.json"), "utf8"));
  assert.equal(context.window.XstarsWpsAddin.ADDIN_VERSION, pkg.version);
  const ribbon = fs.readFileSync(path.join(__dirname, "..", "ribbon.xml"), "utf8");
  assert.match(ribbon, /<button id="xstarsAbout"[^>]*onAction="OnAction"/);
});

test("short WPS ribbon labels are padded so the icons sit evenly", () => {
  const ribbon = fs.readFileSync(path.join(__dirname, "..", "ribbon.xml"), "utf8");
  const label = (id) => ribbon.match(new RegExp(`id="${id}" label="([^"]*)"`))[1];
  for (const id of ["xstarsQPCR", "xstarsCCK8", "xstarsELISA", "xstarsAbout"]) {
    assert.match(label(id), /^&#8203;(&#160;)+[^&]+(&#160;)+&#8203;$/);
  }
  for (const id of [
    "xstarsFigureStyleMenu", "xstarsFigureSizeMenu", "xstarsFigurePaletteMenu",
    "xstarsMorePresetsMenu",
  ]) {
    assert.match(label(id), /^&#8203;(&#160;)+[A-Za-z]+$/);
  }
  assert.equal(label("xstarsQuickRun"), "Quick Run");
});

test("SuperPlot is a top-level Experiment Presets button", () => {
  const ribbon = fs.readFileSync(path.join(__dirname, "..", "ribbon.xml"), "utf8");
  const presets = ribbon.split('id="xstarsPresetsGroup"', 2)[1].split("</group>", 1)[0];
  assert.match(presets, /<button id="xstarsSuperPlot"[^>]*label="SuperPlot"[^>]*size="large"/);
  assert.ok(presets.indexOf('id="xstarsELISA"') < presets.indexOf('id="xstarsSuperPlot"'));
  assert.ok(presets.indexOf('id="xstarsSuperPlot"') < presets.indexOf('id="xstarsMorePresetsMenu"'));
  const more = presets.split('id="xstarsMorePresetsMenu"', 2)[1];
  assert.equal(more.includes('id="xstarsSuperPlot"'), false);
  assert.equal(more.includes("SuperPlot"), false);
});

test("every ribbon control runs a command and has its own icon", () => {
  const fs = require("node:fs");
  const path = require("node:path");
  const root = path.join(__dirname, "..");
  const ribbon = fs.readFileSync(path.join(root, "ribbon.xml"), "utf8");
  const { context } = loadAddin(
    () => jsonResponse({ ok: false }, false, 500),
    makeHost().application,
  );
  const addin = context.window.XstarsWpsAddin;
  const actions = [...ribbon.matchAll(/<button id="(\w+)"[^>]*onAction=/g)].map((m) => m[1]);
  for (const id of actions) {
    assert.ok(addin.CONTROL_COMMANDS[id], `${id} has no command`);
  }
  const imaged = [...ribbon.matchAll(/<(?:button|menu) id="(\w+)"[^>]*getImage=/g)].map((m) => m[1]);
  const icons = new Set();
  for (const id of imaged) {
    const file = context.window.GetImage({ Id: id });
    assert.ok(addin.CONTROL_IMAGES[id], `${id} has no icon`);
    assert.ok(fs.existsSync(path.join(root, file)), file);
    icons.add(file);
  }
  assert.equal(icons.size, imaged.length);
});

function dataCheckAddin(findings, withDialog) {
  const host = makeHost();
  const dialogs = [];
  if (withDialog) {
    host.application.ShowDialog = (...args) => dialogs.push(args);
  }
  const loaded = loadAddin((url, init) => {
    if (url.endsWith("/health")) {
      return jsonResponse({ ok: true, service: "xstars-wps-service", port: 3892 });
    }
    const request = JSON.parse(init.body);
    return jsonResponse({
      version: "1.0",
      ok: true,
      command: request.command,
      message: findings.length ? "两组逐行相同" : "没有发现重复的组或数值",
      findings,
      writebackPlan: { version: "1.0", tables: [], images: [], statusMessage: "checked" },
    });
  }, host.application);
  loaded.context.window.location = { href: "http://127.0.0.1:3890/addin/index.html" };
  return { ...loaded, dialogs };
}

test("Data Check results open the message page, not alert() with its warning icon", async () => {
  const clean = dataCheckAddin([], true);
  await clean.context.window.XstarsWpsAddin.runDataCheck();
  assert.equal(clean.alerts.length, 0);
  assert.equal(clean.dialogs.length, 1);
  const url = new URL(clean.dialogs[0][0]);
  assert.equal(url.pathname, "/addin/assets/message.html");
  assert.equal(url.searchParams.get("kind"), "info");
  assert.equal(url.searchParams.get("text"), "没有发现重复的组或数值");
  assert.equal(clean.dialogs[0][4], true);

  const found = dataCheckAddin([{ kind: "identical", level: "warning", groups: ["A", "B"] }], true);
  await found.context.window.XstarsWpsAddin.runDataCheck();
  assert.equal(new URL(found.dialogs[0][0]).searchParams.get("kind"), "warning");

  const noted = dataCheckAddin([{ kind: "repeated", level: "note", groups: ["A"] }], true);
  await noted.context.window.XstarsWpsAddin.runDataCheck();
  assert.equal(new URL(noted.dialogs[0][0]).searchParams.get("kind"), "info");
});

test("without ShowDialog the message falls back to alert()", async () => {
  const plain = dataCheckAddin([], false);
  await plain.context.window.XstarsWpsAddin.runDataCheck();
  assert.equal(plain.dialogs.length, 0);
  assert.deepEqual(plain.alerts, ["XSTARS Data Check\n没有发现重复的组或数值"]);
});

test("the message page exists and shows a tick for info and a triangle for warnings", () => {
  const page = fs.readFileSync(path.join(__dirname, "..", "assets", "message.html"), "utf8");
  assert.match(page, /id="icon-info"/);
  assert.match(page, /id="icon-warning"[^>]*hidden/);
  assert.match(page, /params\.get\("kind"\) === "warning"/);
  assert.match(page, /textContent = params\.get\("text"\)/);  // text, never HTML
  // The icons are SVG elements, which ignore `.hidden = ...`: the warning
  // triangle never appeared. The attribute must be toggled.
  assert.match(page, /getElementById\("icon-warning"\)\.toggleAttribute\("hidden"/);
  assert.match(page, /getElementById\("icon-info"\)\.toggleAttribute\("hidden"/);
  assert.doesNotMatch(page, /\)\.hidden\s*=/);
});
