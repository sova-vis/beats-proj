const STATUS_LABELS = {
  queued: "Queued",
  running: "Running",
  completed: "Completed",
  failed: "Failed",
};

const STAGE_LABELS = {
  upload_received: "Upload Received",
  beat_detection: "Beat Detection",
  pose_detection: "Pose Detection",
  punch_detection: "Punch Detection",
  comparison: "Comparison",
  final_render: "Final Render",
  completed: "Completed",
};

export function formatStatus(status) {
  return STATUS_LABELS[status] ?? status ?? "--";
}

export function formatStage(stage) {
  return STAGE_LABELS[stage] ?? stage ?? "--";
}

export function formatDateTime(value) {
  if (!value) {
    return "--";
  }

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return String(value);
  }

  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

export function formatTimestamp(value) {
  if (value === null || value === undefined || value === "") {
    return "--";
  }
  return String(value);
}

export function formatRatio(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "--";
  }
  return `${(Number(value) * 100).toFixed(1)}%`;
}

export function formatNumber(value) {
  if (value === null || value === undefined || value === "") {
    return "--";
  }
  return new Intl.NumberFormat().format(Number(value));
}

export function formatSeconds(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "--";
  }
  return `${Number(value).toFixed(3)}s`;
}

export function windowRangeLabel(windowItem) {
  if (!windowItem) {
    return "--";
  }
  return `${windowItem.start_timestamp} to ${windowItem.end_timestamp}`;
}
