/**
 * Vehicle Intelligence — Frontend Logic
 * Pure vanilla JS — no frameworks, no dependencies.
 *
 * State machine:
 *   idle → uploading → uploaded → configuring → processing → done
 */

/* ────────────────────────────────────────────────────────────
   STATE
   ──────────────────────────────────────────────────────────── */
const state = {
  jobId: null,
  calibPoints: [],        // homography image points [{x, y}]
  calibImageSize: null,   // {w, h} of the calibration frame image
  pollTimer: null,
  cameraType: 'unknown',
  activeTab: 'homography',
  jobs: [],
  vehicleRecords: [],
  plateRecords: [],
  vehiclePage: 1,
  platePage: 1,
  reportPage: 1,
  pageSize: 8,
  vehicleSort: { key: 'time', direction: 'desc' },
  previewUrl: null,
};

/* ────────────────────────────────────────────────────────────
   DOM REFS
   ──────────────────────────────────────────────────────────── */
const $ = (id) => document.getElementById(id);

const ui = {
  // Header
  statusDot:   $('statusDot'),
  statusText:  $('statusText'),
  topbarStatusDot: $('topbarStatusDot'),
  topbarStatusText: $('topbarStatusText'),
  topbarPageTitle: $('topbarPageTitle'),
  sidebar: $('sidebar'),
  sidebarScrim: $('sidebarScrim'),
  mobileNavToggle: $('mobileNavToggle'),

  // Upload
  dropZone:    $('dropZone'),
  fileInput:   $('fileInput'),
  videoPreview: $('videoPreview'),
  imagePreview: $('imagePreview'),
  videoMetaCard: $('videoMetaCard'),
  metaGrid:    $('metaGrid'),
  uploadError: $('uploadError'),
  uploadProgress: $('uploadProgress'),
  uploadProgressFill: $('uploadProgressFill'),
  uploadProgressLabel: $('uploadProgressLabel'),

  // Config
  configSection: $('configSection'),
  camFixed:    $('camFixed'),
  camMoving:   $('camMoving'),
  camUnknown:  $('camUnknown'),
  calibPanel:  $('calibPanel'),
  movingCamWarn: $('movingCamWarn'),
  startProcessBtn: $('startProcessBtn'),

  // Calibration — homography
  tabHomography: $('tabHomography'),
  tabTwoGate:    $('tabTwoGate'),
  tabContentHomography: $('tabContentHomography'),
  tabContentTwoGate:    $('tabContentTwoGate'),
  calibFrame:  $('calibFrame'),
  calibCanvas: $('calibCanvas'),
  frameLoader: $('frameLoader'),
  frameWrap:   $('frameWrap'),
  pointStatus: $('pointStatus'),
  clearPointsBtn: $('clearPointsBtn'),
  realWidth:   $('realWidth'),
  realLength:  $('realLength'),
  applyHomographyBtn: $('applyHomographyBtn'),
  calibError:  $('calibError'),
  calibSuccess: $('calibSuccess'),

  // Two-gate
  gateAY:  $('gateAY'),
  gateBY:  $('gateBY'),
  gateSep: $('gateSep'),
  applyGateBtn: $('applyGateBtn'),
  gateCalibError: $('gateCalibError'),
  gateCalibSuccess: $('gateCalibSuccess'),

  // Processing
  processingSection: $('processingSection'),
  procSpinner:  $('procSpinner'),
  procStatusText: $('procStatusText'),
  procProgressFill: $('procProgressFill'),
  procMsg:      $('procMsg'),
  procError:    $('procError'),

  // Results
  resultsSection: $('resultsSection'),
  statsGrid:    $('statsGrid'),
  statusBanners: $('statusBanners'),
  resultVideoWrap: $('resultVideoWrap'),
  resultVideo:  $('resultVideo'),
  resultImage:  $('resultImage'),
  downloadVideoBtn: $('downloadVideoBtn'),
  downloadReportBtn: $('downloadReportBtn'),
  vehicleTableBody: $('vehicleTableBody'),
  standalonePlateWrap: $('standalonePlateWrap'),
  standalonePlateTableBody: $('standalonePlateTableBody'),
  newJobBtn:    $('newJobBtn'),

  // Overview and records
  totalVehiclesMetric: $('totalVehiclesMetric'),
  totalPlatesMetric: $('totalPlatesMetric'),
  totalVideosMetric: $('totalVideosMetric'),
  recentJobSearch: $('recentJobSearch'),
  recentJobFilter: $('recentJobFilter'),
  recentJobDateFilter: $('recentJobDateFilter'),
  recentJobsBody: $('recentJobsBody'),
  overviewVehiclesBody: $('overviewVehiclesBody'),
  overviewAnalyzeBtn: $('overviewAnalyzeBtn'),
  overviewRefreshBtn: $('overviewRefreshBtn'),
  vehicleSearch: $('vehicleSearch'),
  vehicleTypeFilter: $('vehicleTypeFilter'),
  vehicleRecordsBody: $('vehicleRecordsBody'),
  vehicleRecordCount: $('vehicleRecordCount'),
  vehiclePagination: $('vehiclePagination'),
  plateSearch: $('plateSearch'),
  plateAssociationFilter: $('plateAssociationFilter'),
  plateRecordsBody: $('plateRecordsBody'),
  plateRecordCount: $('plateRecordCount'),
  platePagination: $('platePagination'),
  reportSearch: $('reportSearch'),
  reportFilter: $('reportFilter'),
  reportsTableBody: $('reportsTableBody'),
  reportCount: $('reportCount'),
  reportPagination: $('reportPagination'),
  calibrationLatestJob: $('calibrationLatestJob'),
  calibrationLatestStatus: $('calibrationLatestStatus'),
  openVideoAnalysisBtn: $('openVideoAnalysisBtn'),
};

/* ────────────────────────────────────────────────────────────
   UTILITY HELPERS
   ──────────────────────────────────────────────────────────── */
function showEl(el)  { el.classList.remove('hidden'); }
function hideEl(el)  { el.classList.add('hidden'); }
function setAlert(el, msg, type = '') {
  el.className = 'alert' + (type ? ` alert-${type}` : '');
  el.textContent = msg;
  showEl(el);
}
function fmt(n, dec = 1) {
  return n == null ? 'N/A' : Number(n).toFixed(dec);
}
function escapeHTML(value) {
  return String(value ?? '').replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[char]));
}

const viewTitles = {
  overviewView: 'Overview',
  videoAnalysisView: 'Video Analysis',
  vehicleRecordsView: 'Vehicle Records',
  numberPlatesView: 'Number Plates',
  speedCalibrationView: 'Speed & Calibration',
  reportsView: 'Reports',
};

function setActiveView(viewId) {
  if (!viewTitles[viewId]) return;
  document.querySelectorAll('.page-view').forEach(view => {
    view.classList.toggle('hidden', view.id !== viewId);
  });
  document.querySelectorAll('.side-nav .nav-link').forEach(link => {
    const active = link.dataset.view === viewId;
    link.classList.toggle('active', active);
    if (active) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  ui.topbarPageTitle.textContent = viewTitles[viewId];
  ui.sidebar.classList.remove('is-open');
  ui.sidebarScrim.classList.add('hidden');
  ui.mobileNavToggle.setAttribute('aria-expanded', 'false');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

document.querySelectorAll('[data-view]').forEach(link => {
  link.addEventListener('click', event => {
    event.preventDefault();
    setActiveView(link.dataset.view);
  });
});
ui.mobileNavToggle.addEventListener('click', () => {
  const isOpen = ui.sidebar.classList.toggle('is-open');
  ui.sidebarScrim.classList.toggle('hidden', !isOpen);
  ui.mobileNavToggle.setAttribute('aria-expanded', String(isOpen));
});
ui.sidebarScrim.addEventListener('click', () => {
  ui.sidebar.classList.remove('is-open');
  ui.sidebarScrim.classList.add('hidden');
  ui.mobileNavToggle.setAttribute('aria-expanded', 'false');
});
ui.overviewAnalyzeBtn.addEventListener('click', () => {
  setActiveView('videoAnalysisView');
  ui.dropZone.focus();
});
ui.openVideoAnalysisBtn.addEventListener('click', () => setActiveView('videoAnalysisView'));
ui.overviewRefreshBtn.addEventListener('click', loadDashboardData);

function plateCount(job) {
  const associated = (job.vehicles || []).filter(vehicle => vehicle.plate_text).length;
  return associated + (job.standalone_plates || []).length;
}

function statusMarkup(status) {
  const label = {
    done: 'Completed', error: 'Failed', processing: 'Processing',
    queued: 'Queued', uploaded: 'Uploaded',
  }[status] || escapeHTML(status || 'Unknown');
  return `<span class="status-pill ${escapeHTML(status || '')}">${label}</span>`;
}

function mediaLabel(mediaType) {
  return mediaType === 'image' ? 'Image' : 'Video';
}

function formatCreatedAt(timestamp) {
  return timestamp ? new Date(timestamp * 1000).toLocaleString() : '—';
}

function formatLocalDate(timestamp) {
  if (!timestamp) return '';
  const date = new Date(timestamp * 1000);
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
}

function formatSeenTime(job, seconds) {
  if (job.media_type === 'image') return 'Still image';
  return seconds == null ? '—' : `${fmt(seconds, 2)} s`;
}

function getVehicleRecords() {
  return state.jobs.flatMap(job => (job.status === 'done' ? job.vehicles || [] : []).map(vehicle => ({
    ...vehicle,
    job_id: job.job_id,
    filename: job.filename,
    media_type: job.media_type,
    record_id: `${job.job_id}:${vehicle.track_id}`,
  })));
}

function getPlateRecords() {
  return state.jobs.filter(job => job.status === 'done').flatMap(job => {
    const associated = (job.vehicles || [])
      .filter(vehicle => vehicle.plate_text)
      .map(vehicle => ({
        plate_text: vehicle.plate_text,
        plate_confidence: vehicle.plate_confidence,
        detection_confidence: vehicle.plate_detection_confidence,
        plate_crop_url: vehicle.plate_crop_url,
        vehicle_id: vehicle.track_id,
        vehicle_type: vehicle.class_name,
        detection_time: formatSeenTime(job, vehicle.first_seen),
        associated: true,
        job_id: job.job_id,
        filename: job.filename,
      }));
    const standalone = (job.standalone_plates || []).map(plate => ({
      ...plate,
      plate_crop_url: plate.plate_crop_url,
      vehicle_id: null,
      vehicle_type: 'Not detected',
      detection_time: formatSeenTime(job, null),
      associated: false,
      job_id: job.job_id,
      filename: job.filename,
    }));
    return associated.concat(standalone);
  });
}

async function loadDashboardData() {
  try {
    const response = await fetch('/api/jobs');
    const data = await response.json();
    if (!response.ok || !Array.isArray(data.jobs)) {
      throw new Error(data.error || 'Could not load processing history.');
    }
    state.jobs = data.jobs;
    state.vehicleRecords = getVehicleRecords();
    state.plateRecords = getPlateRecords();
    renderDashboard();
  } catch (error) {
    console.error('Could not load dashboard data:', error);
    ui.recentJobsBody.innerHTML = `<tr><td class="empty-cell" colspan="7">${escapeHTML(error.message)}</td></tr>`;
    ui.overviewVehiclesBody.innerHTML = `<tr><td class="empty-cell" colspan="6">Vehicle records are unavailable.</td></tr>`;
  }
}

function renderDashboard() {
  const completed = state.jobs.filter(job => job.status === 'done');
  ui.totalVehiclesMetric.textContent = completed.reduce(
    (total, job) => total + (job.total_vehicles ?? (job.vehicles || []).length), 0
  );
  ui.totalPlatesMetric.textContent = completed.reduce((total, job) => total + plateCount(job), 0);
  ui.totalVideosMetric.textContent = completed.filter(job => job.media_type === 'video').length;
  renderRecentJobs();
  renderOverviewVehicles();
  renderVehicleRecords();
  renderPlateRecords();
  renderReports();
  renderCalibrationSummary();
}

function renderRecentJobs() {
  const query = ui.recentJobSearch.value.trim().toLowerCase();
  const status = ui.recentJobFilter.value;
  const date = ui.recentJobDateFilter.value;
  const jobs = state.jobs.filter(job =>
    (!query || job.filename.toLowerCase().includes(query))
      && (status === 'all' || job.status === status)
      && (!date || formatLocalDate(job.created_at) === date)
  ).slice(0, 8);

  if (!jobs.length) {
    ui.recentJobsBody.innerHTML = `<tr><td class="empty-cell" colspan="7">${state.jobs.length ? 'No jobs match these filters.' : 'No processing jobs in this application session yet.'}</td></tr>`;
    return;
  }
  ui.recentJobsBody.innerHTML = jobs.map(job => `
    <tr>
      <td><div class="file-cell"><span class="file-type-icon" aria-hidden="true">${job.media_type === 'image' ? 'IMG' : 'VID'}</span><span class="file-cell-name" title="${escapeHTML(job.filename)}">${escapeHTML(job.filename)}</span></div></td>
      <td>${mediaLabel(job.media_type)}</td>
      <td>${statusMarkup(job.status)}</td>
      <td>${job.total_vehicles ?? '—'}</td>
      <td>${job.status === 'done' ? plateCount(job) : '—'}</td>
      <td>${formatCreatedAt(job.created_at)}</td>
      <td><button class="table-link" type="button" data-open-job="${escapeHTML(job.job_id)}">Open</button></td>
    </tr>
  `).join('');
}

function renderOverviewVehicles() {
  const vehicles = state.vehicleRecords.slice(0, 5);
  if (!vehicles.length) {
    ui.overviewVehiclesBody.innerHTML = '<tr><td class="empty-cell" colspan="6">No completed vehicle records in this session.</td></tr>';
    return;
  }
  ui.overviewVehiclesBody.innerHTML = vehicles.map(vehicle => `
    <tr>
      <td><span title="${escapeHTML(vehicle.filename)}">#${escapeHTML(vehicle.track_id)}</span></td>
      <td>${escapeHTML(vehicle.class_name)}</td>
      <td>${vehicle.plate_text ? `<span class="tag tag-blue">${escapeHTML(vehicle.plate_text)}</span>` : '—'}</td>
      <td>${formatSeenTime(vehicle, vehicle.first_seen)}</td>
      <td>${vehicle.speed_available && vehicle.speed_kmh != null ? `${fmt(vehicle.speed_kmh)} km/h` : 'Unavailable'}</td>
      <td>${vehicle.plate_text ? '<span class="tag tag-green">Recognized</span>' : '<span class="tag">No read</span>'}</td>
    </tr>
  `).join('');
}

function paginateRows(container, count, currentPage, onPage) {
  const pageCount = Math.max(1, Math.ceil(count / state.pageSize));
  const page = Math.min(currentPage, pageCount);
  container.innerHTML = `
    <button type="button" data-page="${page - 1}" aria-label="Previous page" ${page <= 1 ? 'disabled' : ''}>‹</button>
    <span>Page ${page} of ${pageCount}</span>
    <button type="button" data-page="${page + 1}" aria-label="Next page" ${page >= pageCount ? 'disabled' : ''}>›</button>
  `;
  container.querySelectorAll('[data-page]').forEach(button => {
    button.addEventListener('click', () => onPage(Number(button.dataset.page)));
  });
  return page;
}

function renderVehicleRecords() {
  const query = ui.vehicleSearch.value.trim().toLowerCase();
  const types = [...new Set(state.vehicleRecords.map(vehicle => vehicle.class_name))].sort();
  const previousType = ui.vehicleTypeFilter.value;
  ui.vehicleTypeFilter.innerHTML = '<option value="all">All vehicle types</option>' +
    types.map(value => `<option value="${escapeHTML(value)}">${escapeHTML(value)}</option>`).join('');
  ui.vehicleTypeFilter.value = types.includes(previousType) ? previousType : 'all';
  const filtered = state.vehicleRecords.filter(vehicle =>
    (!query || `${vehicle.track_id} ${vehicle.class_name} ${vehicle.plate_text || ''} ${vehicle.filename}`.toLowerCase().includes(query))
      && (ui.vehicleTypeFilter.value === 'all' || vehicle.class_name === ui.vehicleTypeFilter.value)
  );
  const key = state.vehicleSort.key;
  const direction = state.vehicleSort.direction === 'asc' ? 1 : -1;
  filtered.sort((a, b) => {
    const left = key === 'type' ? a.class_name
      : key === 'speed' ? (a.speed_available ? a.speed_kmh : -Infinity)
        : key === 'id' ? String(a.track_id)
          : (a.first_seen ?? -Infinity);
    const right = key === 'type' ? b.class_name
      : key === 'speed' ? (b.speed_available ? b.speed_kmh : -Infinity)
        : key === 'id' ? String(b.track_id)
          : (b.first_seen ?? -Infinity);
    return (typeof left === 'string' ? left.localeCompare(right) : left - right) * direction;
  });
  const page = paginateRows(ui.vehiclePagination, filtered.length, state.vehiclePage, next => {
    state.vehiclePage = next;
    renderVehicleRecords();
  });
  state.vehiclePage = page;
  ui.vehicleRecordCount.textContent = `${filtered.length} ${filtered.length === 1 ? 'record' : 'records'}`;
  const rows = filtered.slice((page - 1) * state.pageSize, page * state.pageSize);
  if (!rows.length) {
    ui.vehicleRecordsBody.innerHTML = `<tr><td class="empty-cell" colspan="7">${state.vehicleRecords.length ? 'No vehicle records match these filters.' : 'No vehicle records are available until a job completes.'}</td></tr>`;
    return;
  }
  ui.vehicleRecordsBody.innerHTML = rows.map(vehicle => `
    <tr>
      <td><strong>#${escapeHTML(vehicle.track_id)}</strong><small class="cell-subtext">${escapeHTML(vehicle.filename)}</small></td>
      <td>${escapeHTML(vehicle.class_name)}</td>
      <td>${vehicle.plate_text ? `<span class="tag tag-blue">${escapeHTML(vehicle.plate_text)}</span>` : '—'}</td>
      <td>${formatSeenTime(vehicle, vehicle.first_seen)}</td>
      <td>${vehicle.media_type === 'image' ? '<span class="tag">Single frame</span>' : '<span class="tag tag-green">Tracked</span>'}</td>
      <td>${vehicle.speed_available && vehicle.speed_kmh != null ? `${fmt(vehicle.speed_kmh)} km/h` : '<span class="tag">Unavailable</span>'}</td>
      <td>${vehicle.plate_text ? '<span class="tag tag-green">Recognized</span>' : '<span class="tag">No read</span>'}</td>
    </tr>
  `).join('');
}

function renderPlateRecords() {
  const query = ui.plateSearch.value.trim().toLowerCase();
  const association = ui.plateAssociationFilter.value;
  const filtered = state.plateRecords.filter(plate =>
    (!query || `${plate.plate_text} ${plate.filename} ${plate.vehicle_type}`.toLowerCase().includes(query))
      && (association === 'all' || (association === 'associated' ? plate.associated : !plate.associated))
  );
  const page = paginateRows(ui.platePagination, filtered.length, state.platePage, next => {
    state.platePage = next;
    renderPlateRecords();
  });
  state.platePage = page;
  ui.plateRecordCount.textContent = `${filtered.length} ${filtered.length === 1 ? 'record' : 'records'}`;
  const rows = filtered.slice((page - 1) * state.pageSize, page * state.pageSize);
  if (!rows.length) {
    ui.plateRecordsBody.innerHTML = `<tr><td class="empty-cell" colspan="8">${state.plateRecords.length ? 'No plate records match these filters.' : 'No recognized plates are available until a job completes.'}</td></tr>`;
    return;
  }
  ui.plateRecordsBody.innerHTML = rows.map(plate => `
    <tr>
      <td>${plate.plate_crop_url
        ? `<img class="plate-thumb" src="${escapeHTML(plate.plate_crop_url)}" alt="Crop of plate ${escapeHTML(plate.plate_text)}" loading="lazy" />`
        : '<span class="crop-unavailable">Not available</span>'}</td>
      <td><span class="tag tag-blue">${escapeHTML(plate.plate_text)}</span><small class="cell-subtext">${escapeHTML(plate.filename)}</small></td>
      <td>${escapeHTML(plate.detection_time || '—')}</td>
      <td>${plate.detection_confidence == null ? '—' : `${(plate.detection_confidence * 100).toFixed(0)}%`}</td>
      <td>${plate.plate_confidence == null ? '—' : `${(plate.plate_confidence * 100).toFixed(0)}%`}</td>
      <td>${plate.associated ? `#${escapeHTML(plate.vehicle_id)}` : '—'}</td>
      <td>${escapeHTML(plate.vehicle_type)}</td>
      <td>${plate.associated ? '<span class="tag tag-green">Vehicle associated</span>' : '<span class="tag tag-yellow">Unmatched</span>'}</td>
    </tr>
  `).join('');
}

function renderReports() {
  const query = ui.reportSearch.value.trim().toLowerCase();
  const status = ui.reportFilter.value;
  const filtered = state.jobs.filter(job =>
    (!query || job.filename.toLowerCase().includes(query))
      && (status === 'all' || (status === 'processing' ? ['processing', 'queued', 'uploaded'].includes(job.status) : job.status === status))
  );
  const page = paginateRows(ui.reportPagination, filtered.length, state.reportPage, next => {
    state.reportPage = next;
    renderReports();
  });
  state.reportPage = page;
  ui.reportCount.textContent = `${filtered.length} ${filtered.length === 1 ? 'job' : 'jobs'}`;
  const rows = filtered.slice((page - 1) * state.pageSize, page * state.pageSize);
  if (!rows.length) {
    ui.reportsTableBody.innerHTML = `<tr><td class="empty-cell" colspan="7">${state.jobs.length ? 'No jobs match these filters.' : 'No reports are available in this application session.'}</td></tr>`;
    return;
  }
  ui.reportsTableBody.innerHTML = rows.map(job => {
    const id = encodeURIComponent(job.job_id);
    return `<tr>
      <td><span class="file-cell-name" title="${escapeHTML(job.filename)}">${escapeHTML(job.filename)}</span></td>
      <td>${mediaLabel(job.media_type)} · ${statusMarkup(job.status)}</td>
      <td>${job.total_vehicles ?? '—'}</td>
      <td>${job.status === 'done' ? plateCount(job) : '—'}</td>
      <td>${formatCreatedAt(job.created_at)}</td>
      <td>${job.has_report ? `<a class="table-link" href="/api/jobs/${id}/download/report">Download CSV</a>` : '—'}</td>
      <td>${job.has_output ? `<a class="table-link" href="/api/jobs/${id}/download/${job.media_type === 'image' ? 'image' : 'video'}">Download media</a>` : '—'}</td>
    </tr>`;
  }).join('');
}

function renderCalibrationSummary() {
  const latest = state.jobs.find(job => job.status === 'done');
  if (!latest) {
    ui.calibrationLatestJob.textContent = 'No completed jobs in this session';
    ui.calibrationLatestStatus.textContent = 'Upload a video to configure its calibration.';
    return;
  }
  ui.calibrationLatestJob.textContent = latest.filename;
  ui.calibrationLatestStatus.textContent = latest.calib_status || 'Calibration status is not available.';
}

async function openJob(jobId) {
  try {
    const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    const job = await response.json();
    if (!response.ok) throw new Error(job.error || 'Could not load this job.');
    state.jobId = jobId;
    state.cameraType = job.camera_type || 'unknown';
    ui.camFixed.checked = state.cameraType === 'fixed';
    ui.camMoving.checked = state.cameraType === 'moving';
    ui.camUnknown.checked = state.cameraType === 'unknown';
    hideEl(ui.configSection);
    hideEl(ui.processingSection);
    hideEl(ui.resultsSection);
    setActiveView('videoAnalysisView');
    if (job.status === 'done') {
      showEl(ui.resultsSection);
      await loadResults();
    } else if (['processing', 'queued'].includes(job.status)) {
      showEl(ui.processingSection);
      startPolling();
    } else if (job.status === 'uploaded') {
      showEl(ui.configSection);
      loadCalibFrame();
    } else {
      showEl(ui.processingSection);
      ui.procSpinner.classList.add('hidden');
      setAlert(ui.procError, job.error || job.message || 'This job did not complete successfully.');
    }
  } catch (error) {
    console.error('Could not open processing job:', error);
  }
}

document.addEventListener('click', event => {
  const openButton = event.target.closest('[data-open-job]');
  if (openButton) openJob(openButton.dataset.openJob);
});

[ui.recentJobSearch, ui.recentJobFilter, ui.recentJobDateFilter].forEach(control => {
  control.addEventListener('input', renderRecentJobs);
  control.addEventListener('change', renderRecentJobs);
});
[ui.vehicleSearch, ui.vehicleTypeFilter].forEach(control => {
  control.addEventListener('input', () => { state.vehiclePage = 1; renderVehicleRecords(); });
  control.addEventListener('change', () => { state.vehiclePage = 1; renderVehicleRecords(); });
});
[ui.plateSearch, ui.plateAssociationFilter].forEach(control => {
  control.addEventListener('input', () => { state.platePage = 1; renderPlateRecords(); });
  control.addEventListener('change', () => { state.platePage = 1; renderPlateRecords(); });
});
[ui.reportSearch, ui.reportFilter].forEach(control => {
  control.addEventListener('input', () => { state.reportPage = 1; renderReports(); });
  control.addEventListener('change', () => { state.reportPage = 1; renderReports(); });
});
document.querySelectorAll('[data-sort-vehicle]').forEach(button => {
  button.addEventListener('click', () => {
    const key = button.dataset.sortVehicle;
    state.vehicleSort = {
      key,
      direction: state.vehicleSort.key === key && state.vehicleSort.direction === 'asc' ? 'desc' : 'asc',
    };
    renderVehicleRecords();
  });
});

/* ────────────────────────────────────────────────────────────
   APPLICATION STATUS CHECK
   ──────────────────────────────────────────────────────────── */
async function checkAppStatus() {
  ui.statusDot.className = 'status-dot loading';
  ui.statusText.textContent = 'Checking models…';
  ui.topbarStatusDot.className = 'status-dot loading';
  ui.topbarStatusText.textContent = 'Checking services';
  try {
    const r = await fetch('/api/status');
    const d = await r.json();

    if (d.model_load_error) {
      ui.statusDot.className = 'status-dot error';
      ui.statusText.textContent = 'Model error — check console';
      ui.topbarStatusDot.className = 'status-dot error';
      ui.topbarStatusText.textContent = 'Model error';
    } else if (!d.vehicle_detector || d.plate_detector === 'not_initialised') {
      ui.statusDot.className = 'status-dot warn';
      ui.statusText.textContent = 'Loading models…';
      ui.topbarStatusDot.className = 'status-dot warn';
      ui.topbarStatusText.textContent = 'Loading services';
      setTimeout(checkAppStatus, 3000);
    } else if (d.vehicle_detector && d.plate_available && d.ocr_available) {
      ui.statusDot.className = 'status-dot ok';
      ui.statusText.textContent = 'Models ready';
      ui.topbarStatusDot.className = 'status-dot ok';
      ui.topbarStatusText.textContent = 'Services ready';
    } else {
      ui.statusDot.className = 'status-dot warn';
      const unavailable = [];
      if (!d.plate_available) unavailable.push('plate detector');
      if (!d.ocr_available) unavailable.push('OCR');
      ui.statusText.textContent = `${unavailable.join(' and ')} unavailable`;
      ui.topbarStatusDot.className = 'status-dot warn';
      ui.topbarStatusText.textContent = `${unavailable.join(' and ')} unavailable`;
    }
  } catch {
    ui.statusDot.className = 'status-dot error';
    ui.statusText.textContent = 'Server unreachable';
    ui.topbarStatusDot.className = 'status-dot error';
    ui.topbarStatusText.textContent = 'Server unavailable';
  }
}

/* ────────────────────────────────────────────────────────────
   DRAG-AND-DROP UPLOAD
   ──────────────────────────────────────────────────────────── */
['dragenter', 'dragover'].forEach(evt =>
  ui.dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    ui.dropZone.classList.add('drag-over');
  })
);
['dragleave', 'drop'].forEach(evt =>
  ui.dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    ui.dropZone.classList.remove('drag-over');
  })
);
ui.dropZone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files[0];
  if (file) uploadFile(file);
});
ui.dropZone.addEventListener('click', (event) => {
  if (!event.target.closest('label')) ui.fileInput.click();
});
ui.dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') ui.fileInput.click();
});
ui.fileInput.addEventListener('change', () => {
  if (ui.fileInput.files[0]) uploadFile(ui.fileInput.files[0]);
});

async function uploadFile(file) {
  hideEl(ui.uploadError);
  hideEl(ui.configSection);
  hideEl(ui.processingSection);
  hideEl(ui.resultsSection);
  state.calibPoints = [];

  // Local preview
  const objectUrl = URL.createObjectURL(file);
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = objectUrl;
  const isImage = file.type.startsWith('image/') || /\.(jpg|jpeg|png|bmp|webp|tif|tiff)$/i.test(file.name);
  if (isImage) {
    ui.imagePreview.src = objectUrl;
    hideEl(ui.videoPreview);
    showEl(ui.imagePreview);
  } else {
    ui.videoPreview.src = objectUrl;
    hideEl(ui.imagePreview);
    showEl(ui.videoPreview);
  }
  showEl(ui.videoMetaCard);

  // Show progress
  showEl(ui.uploadProgress);
  ui.uploadProgressFill.style.width = '0%';
  ui.uploadProgressLabel.textContent = 'Uploading…';

  const formData = new FormData();
  formData.append('file', file);

  try {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/upload');

    xhr.upload.addEventListener('progress', (e) => {
      if (e.lengthComputable) {
        const pct = Math.round(e.loaded / e.total * 100);
        ui.uploadProgressFill.style.width = pct + '%';
        ui.uploadProgressLabel.textContent = `Uploading ${pct}%`;
      }
    });

    const result = await new Promise((resolve, reject) => {
      xhr.onload = () => {
        try { resolve(JSON.parse(xhr.responseText)); }
        catch { reject(new Error('Invalid server response')); }
      };
      xhr.onerror = () => reject(new Error('Network error'));
      xhr.send(formData);
    });

    if (xhr.status !== 201 || result.error) {
      throw new Error(result.error || 'Upload failed');
    }

    hideEl(ui.uploadProgress);
    state.jobId = result.job_id;
    renderMeta(result.metadata, file.name);
    showEl(ui.configSection);

    // Load calibration frame
    loadCalibFrame();

  } catch (err) {
    hideEl(ui.uploadProgress);
    setAlert(ui.uploadError, err.message);
  }
}

function renderMeta(meta, filename) {
  const isImage = meta.fps == null;
  const items = [
    { label: 'File',       val: filename },
    { label: 'Media Type', val: isImage ? 'Image' : 'Video' },
    { label: 'Resolution', val: `${meta.width} × ${meta.height}` },
  ];
  if (!isImage) {
    items.push(
      { label: 'Frame Rate', val: `${meta.fps} fps` },
      { label: 'Duration',   val: `${meta.duration_s}s` },
      { label: 'Frames',     val: meta.frame_count },
    );
  }
  ui.metaGrid.innerHTML = items.map(i =>
    `<div class="meta-item">
       <span class="meta-label">${escapeHTML(i.label)}</span>
       <span class="meta-val">${escapeHTML(i.val)}</span>
     </div>`
  ).join('');
}

/* ────────────────────────────────────────────────────────────
   CAMERA TYPE SELECTION
   ──────────────────────────────────────────────────────────── */
document.querySelectorAll('input[name="cameraType"]').forEach(radio => {
  radio.addEventListener('change', () => {
    state.cameraType = radio.value;
    if (radio.value === 'fixed') {
      showEl(ui.calibPanel);
      hideEl(ui.movingCamWarn);
    } else if (radio.value === 'moving') {
      hideEl(ui.calibPanel);
      showEl(ui.movingCamWarn);
    } else {
      hideEl(ui.calibPanel);
      hideEl(ui.movingCamWarn);
    }
  });
});

/* ────────────────────────────────────────────────────────────
   TABS
   ──────────────────────────────────────────────────────────── */
[ui.tabHomography, ui.tabTwoGate].forEach(btn => {
  btn.addEventListener('click', () => {
    state.activeTab = btn.dataset.tab;
    [ui.tabHomography, ui.tabTwoGate].forEach(b => {
      b.classList.remove('active');
      b.setAttribute('aria-selected', 'false');
    });
    btn.classList.add('active');
    btn.setAttribute('aria-selected', 'true');
    [ui.tabContentHomography, ui.tabContentTwoGate].forEach(c => c.classList.remove('active'));
    $(tabContentId(btn.dataset.tab)).classList.add('active');
  });
});

function tabContentId(tab) {
  if (tab === 'two_gate') return 'tabContentTwoGate';
  return 'tabContentHomography';
}

/* ────────────────────────────────────────────────────────────
   CALIBRATION FRAME
   ──────────────────────────────────────────────────────────── */
function loadCalibFrame() {
  if (!state.jobId) return;
  showEl(ui.frameLoader);
  ui.calibFrame.onload = () => {
    hideEl(ui.frameLoader);
    state.calibImageSize = {
      w: ui.calibFrame.naturalWidth,
      h: ui.calibFrame.naturalHeight,
    };
    resizeCanvas();
    drawCalibPoints();
  };
  ui.calibFrame.onerror = () => {
    hideEl(ui.frameLoader);
  };
  ui.calibFrame.src = `/api/jobs/${state.jobId}/frame?idx=0&t=${Date.now()}`;
}

function resizeCanvas() {
  const img = ui.calibFrame;
  ui.calibCanvas.width  = img.clientWidth;
  ui.calibCanvas.height = img.clientHeight;
}
window.addEventListener('resize', () => { resizeCanvas(); drawCalibPoints(); });

/* Click on frame to add calibration points */
ui.frameWrap.addEventListener('click', (e) => {
  if (state.calibPoints.length >= 4) return;

  const rect = ui.calibCanvas.getBoundingClientRect();
  const cx = e.clientX - rect.left;
  const cy = e.clientY - rect.top;

  // Scale to original image coordinates
  const scaleX = state.calibImageSize ? state.calibImageSize.w / rect.width  : 1;
  const scaleY = state.calibImageSize ? state.calibImageSize.h / rect.height : 1;

  state.calibPoints.push({ x: cx * scaleX, y: cy * scaleY, cx, cy });
  drawCalibPoints();
  updatePointStatus();
});

function drawCalibPoints() {
  const ctx = ui.calibCanvas.getContext('2d');
  ctx.clearRect(0, 0, ui.calibCanvas.width, ui.calibCanvas.height);

  const rect = ui.calibFrame.getBoundingClientRect();
  const scaleX = rect.width  / (state.calibImageSize?.w || 1);
  const scaleY = rect.height / (state.calibImageSize?.h || 1);

  const colors = ['#f59e0b', '#10b981', '#60a5fa', '#f43f5e'];

  state.calibPoints.forEach((pt, i) => {
    const dx = pt.x * scaleX;
    const dy = pt.y * scaleY;

    ctx.beginPath();
    ctx.arc(dx, dy, 7, 0, 2 * Math.PI);
    ctx.fillStyle = colors[i];
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = '#fff';
    ctx.font = 'bold 10px Inter';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(i + 1, dx, dy);
  });

  // Draw polygon if ≥ 2 points
  if (state.calibPoints.length >= 2) {
    ctx.beginPath();
    ctx.moveTo(state.calibPoints[0].x * scaleX, state.calibPoints[0].y * scaleY);
    state.calibPoints.forEach(pt => ctx.lineTo(pt.x * scaleX, pt.y * scaleY));
    if (state.calibPoints.length === 4) ctx.closePath();
    ctx.strokeStyle = 'rgba(96,165,250,.6)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function updatePointStatus() {
  const n = state.calibPoints.length;
  ui.pointStatus.textContent = `${n} / 4 points selected`;
  ui.applyHomographyBtn.disabled = n < 4;
}

ui.clearPointsBtn.addEventListener('click', () => {
  state.calibPoints = [];
  drawCalibPoints();
  updatePointStatus();
  hideEl(ui.calibError);
  hideEl(ui.calibSuccess);
});

/* ────────────────────────────────────────────────────────────
   APPLY HOMOGRAPHY CALIBRATION
   ──────────────────────────────────────────────────────────── */
ui.applyHomographyBtn.addEventListener('click', async () => {
  hideEl(ui.calibError);
  hideEl(ui.calibSuccess);

  if (state.calibPoints.length !== 4) {
    setAlert(ui.calibError, 'Select exactly 4 points on the frame first.');
    return;
  }
  const w = parseFloat(ui.realWidth.value);
  const l = parseFloat(ui.realLength.value);
  if (!w || !l || w <= 0 || l <= 0) {
    setAlert(ui.calibError, 'Enter valid positive dimensions for width and length.');
    return;
  }

  const payload = {
    method: 'homography',
    image_points: state.calibPoints.map(p => [p.x, p.y]),
    real_width_m:  w,
    real_length_m: l,
  };

  try {
    const r  = await fetch(`/api/jobs/${state.jobId}/calibrate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || 'Calibration failed');
    setAlert(ui.calibSuccess, 'Homography calibration applied.', 'success');
  } catch (err) {
    setAlert(ui.calibError, err.message);
  }
});

/* ────────────────────────────────────────────────────────────
   APPLY TWO-GATE CALIBRATION
   ──────────────────────────────────────────────────────────── */
ui.applyGateBtn.addEventListener('click', async () => {
  hideEl(ui.gateCalibError);
  hideEl(ui.gateCalibSuccess);

  const ga  = parseFloat(ui.gateAY.value);
  const gb  = parseFloat(ui.gateBY.value);
  const sep = parseFloat(ui.gateSep.value);

  if (isNaN(ga) || isNaN(gb) || isNaN(sep) || sep <= 0) {
    setAlert(ui.gateCalibError, 'Enter valid gate Y-coordinates and a positive separation.');
    return;
  }

  const payload = { method: 'two_gate', gate_a_y: ga, gate_b_y: gb, separation_m: sep };
  try {
    const r = await fetch(`/api/jobs/${state.jobId}/calibrate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || 'Calibration failed');
    setAlert(ui.gateCalibSuccess, 'Two-gate calibration applied.', 'success');
  } catch (err) {
    setAlert(ui.gateCalibError, err.message);
  }
});

/* ────────────────────────────────────────────────────────────
   START PROCESSING
   ──────────────────────────────────────────────────────────── */
ui.startProcessBtn.addEventListener('click', async () => {
  if (!state.jobId) return;

  try {
    const r = await fetch(`/api/jobs/${state.jobId}/process`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ camera_type: state.cameraType }),
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || 'Could not start processing');

    showEl(ui.processingSection);
    ui.processingSection.scrollIntoView({ behavior: 'smooth' });
    startPolling();
  } catch (err) {
    showEl(ui.processingSection);
    setAlert(ui.procError, err.message);
  }
});

/* ────────────────────────────────────────────────────────────
   PROGRESS POLLING
   ──────────────────────────────────────────────────────────── */
function startPolling() {
  stopPolling();
  state.pollTimer = setInterval(pollJob, 1500);
}
function stopPolling() {
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
}

async function pollJob() {
  if (!state.jobId) return;
  try {
    const r = await fetch(`/api/jobs/${state.jobId}`);
    const d = await r.json();
    if (r.status === 404) { stopPolling(); return; }

    ui.procProgressFill.style.width = (d.progress || 0) + '%';
    ui.procMsg.textContent = d.message || '';

    if (d.status === 'done') {
      stopPolling();
      ui.procSpinner.classList.add('hidden');
      ui.procStatusText.textContent = 'Processing complete';
      ui.procProgressFill.style.width = '100%';
      await loadResults();
      await loadDashboardData();
    } else if (d.status === 'error') {
      stopPolling();
      ui.procSpinner.classList.add('hidden');
      ui.procStatusText.textContent = 'Processing failed';
      setAlert(ui.procError, d.error || 'Unknown error during processing');
    }
  } catch { /* network blip — retry next tick */ }
}

/* ────────────────────────────────────────────────────────────
   LOAD & RENDER RESULTS
   ──────────────────────────────────────────────────────────── */
async function loadResults() {
  const r = await fetch(`/api/jobs/${state.jobId}/results`);
  const d = await r.json();
  if (!r.ok || d.error) {
    setAlert(ui.procError, d.error || 'Could not load results');
    return;
  }

  showEl(ui.resultsSection);
  ui.resultsSection.scrollIntoView({ behavior: 'smooth' });

  const res = d.results;
  if (!res) return;

  // Stats
  const speeds = (res.vehicles || [])
    .filter(v => v.speed_available && v.speed_kmh != null)
    .map(v => v.speed_kmh);
  const avgSpeed = speeds.length
    ? speeds.reduce((a, b) => a + b, 0) / speeds.length
    : null;
  const maxSpeed = speeds.length ? Math.max(...speeds) : null;
  const standalonePlates = res.standalone_plates || [];

  ui.statsGrid.innerHTML = [
    { label: 'Vehicles Detected', val: res.total_vehicles ?? 0 },
    { label: 'Plates Read', val: (res.vehicles || []).filter(v => v.plate_text).length + standalonePlates.length },
    { label: 'Avg Speed',   val: avgSpeed != null ? fmt(avgSpeed) + ' km/h' : 'N/A' },
    { label: 'Max Speed',   val: maxSpeed != null ? fmt(maxSpeed) + ' km/h' : 'N/A' },
  ].map(s =>
    `<div class="stat-card">
       <div class="stat-val">${s.val}</div>
       <div class="stat-label">${s.label}</div>
     </div>`
  ).join('');

  // Status banners
  const banners = [];
  if (res.plate_status)  banners.push({ msg: res.plate_status,  cls: res.plate_status.includes('loaded') || res.plate_status.includes('ready') ? 'info' : 'warn' });
  if (res.ocr_status)    banners.push({ msg: res.ocr_status,    cls: 'info' });
  if (res.calib_status)  banners.push({ msg: res.calib_status,  cls: res.calib_status.includes('No valid') ? 'warn' : 'info' });

  ui.statusBanners.innerHTML = banners.map(b =>
    `<div class="alert alert-${escapeHTML(b.cls)}">${escapeHTML(b.msg)}</div>`
  ).join('');

  // Annotated media preview
  if (d.has_video) {
    const videoUrl = `/api/jobs/${state.jobId}/download/video`;
    ui.resultVideo.src = videoUrl;
    hideEl(ui.resultImage);
    showEl(ui.resultVideo);
    showEl(ui.resultVideoWrap);
    ui.downloadVideoBtn.textContent = 'Download annotated video';
    ui.downloadVideoBtn.href = videoUrl;
    showEl(ui.downloadVideoBtn);
  } else if (d.has_image) {
    const imageUrl = `/api/jobs/${state.jobId}/download/image`;
    ui.resultImage.src = imageUrl;
    hideEl(ui.resultVideo);
    showEl(ui.resultImage);
    showEl(ui.resultVideoWrap);
    ui.downloadVideoBtn.textContent = 'Download annotated image';
    ui.downloadVideoBtn.href = imageUrl;
    showEl(ui.downloadVideoBtn);
  }

  // Report
  if (d.has_report) {
    ui.downloadReportBtn.href = `/api/jobs/${state.jobId}/download/report`;
    showEl(ui.downloadReportBtn);
  }

  // Table
  renderVehicleTable(res.vehicles || []);
  renderStandalonePlateTable(standalonePlates);
}

function renderStandalonePlateTable(plates) {
  if (!plates.length) {
    hideEl(ui.standalonePlateWrap);
    ui.standalonePlateTableBody.innerHTML = '';
    return;
  }

  ui.standalonePlateTableBody.innerHTML = plates.map(plate => `
    <tr>
      <td><span class="tag tag-blue">${escapeHTML(plate.plate_text)}</span></td>
      <td>${plate.plate_confidence != null ? (plate.plate_confidence * 100).toFixed(0) + '%' : '—'}</td>
      <td>${plate.detection_confidence != null ? (plate.detection_confidence * 100).toFixed(0) + '%' : '—'}</td>
    </tr>
  `).join('');
  showEl(ui.standalonePlateWrap);
}

function renderVehicleTable(vehicles) {
  if (!vehicles.length) {
    ui.vehicleTableBody.innerHTML =
      '<tr><td colspan="8" style="text-align:center;color:var(--text-muted)">No vehicles detected.</td></tr>';
    return;
  }

  ui.vehicleTableBody.innerHTML = vehicles.map(v => {
    const plateCell = v.plate_text
      ? `<span class="tag tag-blue">${escapeHTML(v.plate_text)}</span>`
      : `<span class="tag tag-yellow">N/A</span>`;

    const confCell = v.plate_confidence
      ? (v.plate_confidence * 100).toFixed(0) + '%'
      : '—';

    const speedCell = v.speed_available && v.speed_kmh != null
      ? `<span class="tag tag-green">${fmt(v.speed_kmh)} km/h</span>`
      : `<span class="tag tag-red">N/A</span>`;

    const calibCell = v.calibration_valid
      ? `<span class="tag tag-green">Valid</span>`
      : `<span class="tag tag-yellow">None</span>`;

    return `<tr>
      <td>#${v.track_id}</td>
      <td>${escapeHTML(v.class_name)}</td>
      <td>${v.first_seen != null ? fmt(v.first_seen, 2) + 's' : '—'}</td>
      <td>${v.last_seen  != null ? fmt(v.last_seen,  2) + 's' : '—'}</td>
      <td>${plateCell}</td>
      <td>${confCell}</td>
      <td>${speedCell}</td>
      <td>${calibCell}</td>
    </tr>`;
  }).join('');
}

/* ────────────────────────────────────────────────────────────
   RESET / NEW JOB
   ──────────────────────────────────────────────────────────── */
ui.newJobBtn.addEventListener('click', () => {
  stopPolling();
  state.jobId = null;
  state.calibPoints = [];
  state.calibImageSize = null;
  state.cameraType = 'unknown';
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  ui.calibFrame.removeAttribute('src');

  // Reset UI
  ui.videoPreview.src = '';
  ui.imagePreview.src = '';
  hideEl(ui.imagePreview);
  hideEl(ui.videoPreview);
  hideEl(ui.videoMetaCard);
  hideEl(ui.uploadError);
  hideEl(ui.uploadProgress);
  hideEl(ui.configSection);
  hideEl(ui.calibPanel);
  hideEl(ui.movingCamWarn);
  hideEl(ui.processingSection);
  hideEl(ui.resultsSection);
  hideEl(ui.downloadVideoBtn);
  hideEl(ui.downloadReportBtn);
  hideEl(ui.resultImage);
  hideEl(ui.resultVideo);
  hideEl(ui.standalonePlateWrap);
  ui.standalonePlateTableBody.innerHTML = '';
  ui.vehicleTableBody.innerHTML = '';

  ui.camUnknown.checked = true;
  ui.fileInput.value = '';
  ui.procSpinner.classList.remove('hidden');
  ui.procStatusText.textContent = 'Starting…';
  ui.procProgressFill.style.width = '0%';
  ui.procMsg.textContent = '';
  hideEl(ui.procError);

  setActiveView('videoAnalysisView');
});

/* ────────────────────────────────────────────────────────────
   INIT
   ──────────────────────────────────────────────────────────── */
checkAppStatus();
loadDashboardData();
