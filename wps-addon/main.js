(function exposeAddin(root) {

  // Keep equal to package.json "version" (checked by tests/main.test.cjs).
  const ADDIN_VERSION = "1.8.1";

  const CONTROL_COMMANDS = Object.freeze({
    xstarsRun: "run",
    xstarsQuickRun: "run_quick",
    xstarsWB: "run_wb",
    xstarsQPCR: "run_qpcr",
    xstarsCCK8: "run_cck8",
    xstarsELISA: "run_elisa",
    xstarsLDH: "run_ldh",
    xstarsLuciferase: "run_luciferase",
    xstarsMigration: "run_migration",
    xstarsSuperPlot: "run_superplot",
    xstarsSurvival: "run_survival",
    xstarsTransform: "run_transform_only",
    xstarsStandardCurve: "run_standard_curve",
    xstarsBCA: "run_bca",
    xstarsProtocols: "run_protocols",
    xstarsDataCheck: "run_data_check",
    xstarsExport: "run_export",
    xstarsResetSettings: "run_reset_settings",
    xstarsAbout: "run_about",
    xstarsStyleTint: "run_set_style_tint",
    xstarsStyleOpen: "run_set_style_open",
    xstarsStyleSolid: "run_set_style_solid",
    xstarsFrameOn: "run_set_frame_on",
    xstarsFrameOff: "run_set_frame_off",
    xstarsSizePaper: "run_set_size_paper",
    xstarsSizeStandard: "run_set_size_standard",
    xstarsSizeSlides: "run_set_size_slides",
    xstarsFigurePaletteXSTARS: "run_set_figure_palette_xstars",
    xstarsFigurePaletteColorblind: "run_set_figure_palette_colorblind",
    xstarsFigurePaletteGray: "run_set_figure_palette_gray",
    xstarsFigurePaletteNPG: "run_set_figure_palette_nature",
    xstarsFigurePaletteLancet: "run_set_figure_palette_lancet",
    xstarsFigurePaletteNEJM: "run_set_figure_palette_nejm",
  });

  const SELECTION_COMMANDS = Object.freeze([
    "run",
    "run_quick",
    "run_wb",
    "run_qpcr",
    "run_cck8",
    "run_ldh",
    "run_luciferase",
    "run_migration",
    "run_superplot",
    "run_survival",
    "run_transform_only",
    "run_data_check",
  ]);
  const DIALOG_COMMANDS = Object.freeze([
    "run", "run_wb", "run_qpcr", "run_cck8", "run_ldh", "run_luciferase", "run_migration",
    "run_superplot", "run_survival",
  ]);
  const PICTURE_ID = /^XSTARS_[0-9]{8}_[0-9a-z]{8,32}$/;

  let client = null;

  function dependencies() {
    const service = root.XstarsServiceClient;
    const spreadsheet = root.XstarsSpreadsheet;
    if (!service || !spreadsheet) {
      throw new Error("XSTARS 加载项脚本不完整，请重新安装加载项。");
    }
    return { service, spreadsheet };
  }

  function getClient(service) {
    if (!client) {
      client = new service.WpsServiceClient(root.XSTARS_WPS_CONFIG);
    }
    return client;
  }

  function reportError(application, modules, error) {
    const message = modules && error && error.code
      ? modules.service.toUserMessage(error)
      : String(error && error.message ? error.message : error);
    if (modules) {
      modules.spreadsheet.showError(application, message);
    } else if (typeof root.alert === "function") {
      root.alert(message);
    }
    return { error, message };
  }

  function hasDataSelection(selection) {
    return selection && selection.values.length > 1 && !selection.values.every(
      (row) => row.every((value) => value === null ||
        (typeof value === "string" && value.trim() === "")),
    );
  }

  async function runCommand(command, options) {
    const application = root.Application;
    let modules;
    try {
      modules = dependencies();
      modules.spreadsheet.setStatus(application, "XSTARS: 正在处理…");
      const supplied = options || {};
      const dialogCommand = DIALOG_COMMANDS.includes(command);
      const interactive = dialogCommand && root.XSTARS_WPS_CONFIG &&
        root.XSTARS_WPS_CONFIG.inDialogSelection === true;
      let selection = "selection" in supplied ? supplied.selection : null;
      if (!("selection" in supplied) && SELECTION_COMMANDS.includes(command)) {
        try {
          selection = modules.spreadsheet.readSelection(application);
          if ((dialogCommand || command === "run_quick") && !hasDataSelection(selection)) {
            selection = null;
          }
        } catch (error) {
          if (!dialogCommand && command !== "run_quick") {
            throw error;
          }
        }
      }
      let expectedContext = supplied.expectedContext || selection || {
        sheet: application && application.ActiveSheet ? application.ActiveSheet.Name : "",
      };
      const chooseRange = (interaction) => {
        const picked = modules.spreadsheet.promptRange(
          application, interaction.prompt || "请选择含表头的连续数据区域", "XSTARS — 选择数据",
        );
        if (picked && !hasDataSelection(picked)) {
          throw new modules.service.ServiceError("INVALID_SELECTION", "Select more than one row with nonempty data and headers");
        }
        if (picked && picked.sheet !== expectedContext.sheet) {
          throw new Error(`请选择工作表“${expectedContext.sheet}”上的连续区域`);
        }
        if (picked) {
          selection = picked;
          expectedContext = supplied.expectedContext || selection;
        }
        return picked;
      };
      if (!selection && (command === "run_quick" || (dialogCommand && !interactive))) {
        selection = chooseRange({});
        if (!selection) {
          modules.spreadsheet.setStatus(application, "XSTARS: 补选已取消");
          return { cancelled: true };
        }
      }
      const serviceClient = getClient(modules.service);
      const extra = { ...(supplied.extra || {}) };
      if (dialogCommand) {
        extra.interactionEnabled = Boolean(interactive);
      }
      let response;
      try {
        response = await serviceClient.command(
          command, selection, supplied.config || {}, extra,
          interactive ? { onInteraction: (interaction) => {
            try {
              return chooseRange(interaction);
            } catch (error) {
              reportError(application, modules, error);
              return null;
            }
          } } : undefined,
        );
      } catch (error) {
        if (!dialogCommand || !["INTERACTION_UNAVAILABLE", "INVALID_SELECTION", "INVALID_REQUEST"].includes(error.code)) {
          throw error;
        }
        // Older brokers do not recognize the capability field or the interaction endpoint.
        if (!selection || error.code !== "INVALID_REQUEST") {
          selection = chooseRange({});
        }
        if (!selection) {
          modules.spreadsheet.setStatus(application, "XSTARS: 补选已取消");
          return { cancelled: true };
        }
        delete extra.interactionEnabled;
        response = await serviceClient.command(command, selection, supplied.config || {}, extra);
      }
      const writeback = modules.spreadsheet.executeWritebackPlan(
        application,
        response.writebackPlan,
        expectedContext,
      );
      return { response, selection, writeback };
    } catch (error) {
      return reportError(application, modules, error);
    }
  }

  async function runElisa() {
    const application = root.Application;
    let modules;
    try {
      modules = dependencies();
      modules.spreadsheet.setStatus(application, "XSTARS: 请选择 ELISA 标准品区域…");
      const standard = modules.spreadsheet.promptRange(
        application,
        "请框选 ELISA 标准品区域（首行为浓度表头）",
        "XSTARS ELISA — 标准品",
      );
      if (!standard) {
        modules.spreadsheet.setStatus(application, "XSTARS: ELISA 已取消");
        return { cancelled: true, stage: "standard" };
      }
      modules.spreadsheet.setStatus(application, "XSTARS: 请选择 ELISA 样本区域…");
      const sample = modules.spreadsheet.promptRange(
        application,
        "请框选 ELISA 样本区域（首行为分组表头）",
        "XSTARS ELISA — 样本",
      );
      if (!sample) {
        modules.spreadsheet.setStatus(application, "XSTARS: ELISA 已取消");
        return { cancelled: true, stage: "sample" };
      }
      if (sample.sheet !== standard.sheet) {
        throw new Error(`ELISA 样本区必须与标准品区位于同一工作表“${standard.sheet}”`);
      }
      return await runCommand("run_elisa", {
        selection: standard,
        expectedContext: standard,
        extra: { sampleSelection: sample },
      });
    } catch (error) {
      return reportError(application, modules, error);
    }
  }

  async function runStandardCurve(command = "run_standard_curve") {
    const application = root.Application;
    const bca = command === "run_bca";
    const tool = bca ? "BCA" : "Standard Curve";
    let modules;
    try {
      modules = dependencies();
      modules.spreadsheet.setStatus(application, "XSTARS: 请选择标准品区域…");
      const standard = modules.spreadsheet.promptRange(
        application,
        bca
          ? "请框选 BSA 标准品区域（首行为浓度表头，下面每行一个复孔的 OD）"
          : "请框选标准品区域（首行为浓度表头）",
        `XSTARS ${tool} — 标准品`,
      );
      if (!standard) {
        modules.spreadsheet.setStatus(application, `XSTARS: ${tool} 已取消`);
        return { cancelled: true, stage: "standard" };
      }
      modules.spreadsheet.setStatus(
        application,
        bca ? "XSTARS: 正在设置 BCA 上样…" : "XSTARS: 正在配置标准曲线…",
      );
      const configured = await getClient(modules.service).command(
        command,
        standard,
        {},
        { stage: "configure" },
      );
      modules.spreadsheet.executeWritebackPlan(
        application,
        configured.writebackPlan,
        standard,
      );
      const curveOptions = configured.continuation;
      if (
        !curveOptions ||
        typeof curveOptions.fitMethod !== "string" ||
        typeof curveOptions.backCalculate !== "boolean"
      ) {
        throw new Error(`${tool} 配置响应无效`);
      }
      let sample = null;
      if (curveOptions.backCalculate) {
        modules.spreadsheet.setStatus(application, "XSTARS: 请选择待反算样本区域…");
        sample = modules.spreadsheet.promptRange(
          application,
          bca
            ? "请框选样本 OD 区域（首行为样本名，每列一个样本，每行一个复孔）"
            : "请框选待反算样本区域（首行为分组表头）",
          `XSTARS ${tool} — 样本`,
        );
        if (!sample) {
          modules.spreadsheet.setStatus(application, `XSTARS: ${tool} 已取消`);
          return { cancelled: true, stage: "sample" };
        }
        if (sample.sheet !== standard.sheet) {
          throw new Error(`样本区必须与标准品区位于同一工作表“${standard.sheet}”`);
        }
      }
      return await runCommand(command, {
        selection: standard,
        expectedContext: standard,
        extra: {
          stage: "execute",
          curveOptions,
          ...(sample ? { sampleSelection: sample } : {}),
        },
      });
    } catch (error) {
      return reportError(application, modules, error);
    }
  }

  async function runExport() {
    const application = root.Application;
    let modules;
    try {
      modules = dependencies();
      const shape = modules.spreadsheet.selectedShape(application);
      const format = modules.spreadsheet.promptText(
        application,
        "导出格式：png / tiff / jpg / pdf",
        "XSTARS 高分辨率导出",
        "png",
      );
      if (format === null) {
        modules.spreadsheet.setStatus(application, "XSTARS: 导出已取消");
        return { cancelled: true, stage: "format" };
      }
      const dpiText = modules.spreadsheet.promptText(
        application,
        "DPI（72-1200）",
        "XSTARS 高分辨率导出",
        "300",
      );
      if (dpiText === null) {
        modules.spreadsheet.setStatus(application, "XSTARS: 导出已取消");
        return { cancelled: true, stage: "dpi" };
      }
      const dpi = Number(dpiText);
      const shapeName = typeof shape.Name === "string" ? shape.Name : "";
      const exportRequest = { format: format.toLowerCase(), dpi };
      // The workbook's name now, so the exported figure says which file it is from.
      let workbookName = "";
      try {
        workbookName = application.ActiveWorkbook ? application.ActiveWorkbook.Name : "";
      } catch {
        workbookName = "";
      }
      if (typeof workbookName === "string" && workbookName.trim()) {
        exportRequest.workbook = workbookName.trim().slice(0, 255);
      }
      if (PICTURE_ID.test(shapeName)) {
        exportRequest.pictureId = shapeName;
        exportRequest.clipboard = false;
      } else {
        if (typeof shape.CopyPicture !== "function") {
          throw new Error("所选图片无法复制到剪贴板，且没有 XSTARS 重渲染数据");
        }
        shape.CopyPicture(2, -4147);
        exportRequest.clipboard = true;
      }
      const result = await runCommand("run_export", {
        selection: null,
        extra: { export: exportRequest },
      });
      if (result.response && result.response.export) {
        showMessage(application, "XSTARS 导出完成", result.response.export.path, "info");
      }
      return result;
    } catch (error) {
      return reportError(application, modules, error);
    }
  }

  const ABOUT_LINES = [
    "Quick statistical analysis and publication-quality",
    "visualization inside Excel & WPS.",
    "",
    "Author: Yuxing Dai (Frank) -- SYSU",
    "License: MIT",
    "https://github.com/Frankkk1912/xstars",
  ];

  function aboutDialogUrl(statusMessage) {
    const base = root.location && root.location.href;
    if (!base) {
      return null;
    }
    const url = new URL("assets/about.html", base);
    url.searchParams.set("service", statusMessage || "");
    url.searchParams.set("addin", ADDIN_VERSION);
    return url.href;
  }

  // WPS alert() always shows a warning icon, so About opens its own page when it can.
  function showAboutDialog(application, statusMessage) {
    const url = aboutDialogUrl(statusMessage);
    const host = root.wps && typeof root.wps.ShowDialog === "function"
      ? root.wps
      : application && typeof application.ShowDialog === "function" ? application : null;
    if (!url || !host) {
      return false;
    }
    // WPS scales the size by the display's own factor.
    host.ShowDialog(url, "About XSTARS", 460, 300, true);
    return true;
  }

  // Results (export done, Data Check) open this page instead of alert(), whose
  // fixed warning icon reads as a failure. kind "warning" is for real findings.
  function messageDialogUrl(title, text, kind) {
    const base = root.location && root.location.href;
    if (!base) {
      return null;
    }
    const url = new URL("assets/message.html", base);
    url.searchParams.set("title", title || "XSTARS");
    url.searchParams.set("text", text || "");
    url.searchParams.set("kind", kind === "warning" ? "warning" : "info");
    return url.href;
  }

  function showMessage(application, title, text, kind) {
    const url = messageDialogUrl(title, text, kind);
    const host = root.wps && typeof root.wps.ShowDialog === "function"
      ? root.wps
      : application && typeof application.ShowDialog === "function" ? application : null;
    if (url && host) {
      try {
        const lines = String(text || "").split("\n").length;
        const height = Math.min(520, 190 + 22 * Math.max(1, lines));
        host.ShowDialog(url, title || "XSTARS", 480, height, true);
        return true;
      } catch (_error) {
        // fall through to alert()
      }
    }
    if (typeof root.alert === "function") {
      root.alert(text ? `${title}\n${text}` : title);
    }
    return false;
  }

  async function runAbout() {
    const result = await runCommand("run_about", { selection: null });
    const plan = result && result.response && result.response.writebackPlan;
    if (plan && !showAboutDialog(root.Application, plan.statusMessage) &&
        typeof root.alert === "function") {
      root.alert([plan.statusMessage, `WPS 加载项 v${ADDIN_VERSION}`, "", ...ABOUT_LINES].join("\n"));
    }
    return result;
  }

  // Data Check writes nothing: it shows what the service found.
  async function runDataCheck() {
    const result = await runCommand("run_data_check");
    const response = result && result.response;
    const message = response && response.message;
    if (message) {
      const findings = Array.isArray(response.findings) ? response.findings : [];
      const kind = findings.some((finding) => finding && finding.level === "warning")
        ? "warning"
        : "info";
      showMessage(root.Application, "XSTARS Data Check", message, kind);
    }
    return result;
  }

  function cancelActiveRequest() {
    return client ? client.cancelActiveRequest() : false;
  }

  function OnAddinLoad(ribbonUI) {
    if (root.Application) {
      root.Application.ribbonUI = ribbonUI;
    }
    return true;
  }

  function OnAction(control) {
    const command = control && CONTROL_COMMANDS[control.Id];
    if (command === "run_elisa") {
      void runElisa();
    } else if (command === "run_export") {
      void runExport();
    } else if (command === "run_standard_curve" || command === "run_bca") {
      void runStandardCurve(command);
    } else if (command === "run_about") {
      void runAbout();
    } else if (command === "run_data_check") {
      void runDataCheck();
    } else if (command) {
      void runCommand(command);
    }
    return true;
  }

  const CONTROL_IMAGES = Object.freeze({
    xstarsRun: "run",
    xstarsQuickRun: "quick-run",
    xstarsWB: "western-blot",
    xstarsQPCR: "qpcr",
    xstarsCCK8: "cck8",
    xstarsELISA: "elisa",
    xstarsSuperPlot: "superplot",
    xstarsMorePresetsMenu: "more-presets",
    xstarsTransform: "transform",
    xstarsStandardCurve: "standard-curve",
    xstarsProtocols: "protocols",
    xstarsDataCheck: "data-check",
    xstarsExport: "export",
    xstarsFigureStyleMenu: "style",
    xstarsFigureSizeMenu: "size",
    xstarsFigurePaletteMenu: "palette",
    xstarsResetSettings: "reset",
    xstarsAbout: "about",
  });

  function GetImage(control) {
    const name = (control && CONTROL_IMAGES[control.Id]) || "run";
    return `assets/${name}.svg`;
  }

  root.OnAddinLoad = OnAddinLoad;
  root.OnAction = OnAction;
  root.GetImage = GetImage;
  root.XstarsWpsAddin = Object.freeze({
    ADDIN_VERSION,
    CONTROL_COMMANDS,
    CONTROL_IMAGES,
    runAbout,
    cancelActiveRequest,
    runCommand,
    runDataCheck,
    runElisa,
    runExport,
    runStandardCurve,
  });
})(typeof window === "undefined" ? globalThis : window);
