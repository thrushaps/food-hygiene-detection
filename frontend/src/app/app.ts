
import { Component, OnDestroy, OnInit, ChangeDetectorRef } from '@angular/core';
import { CommonModule } from '@angular/common';

interface Violation {
  Date?: string;
  Time?: string;
  Person?: string;
  'Missing Equipment'?: string;
  Status?: string;
  Snapshot?: string;
  snapshot_url?: string | null;
  date?: string;
  time?: string;
  person?: string;
  missing_equipment?: string;
  status?: string;
  snapshot?: string;
}

interface DashboardStats {
  total_violations: number;
  total_records: number;
  status: string;
}

interface LivePerson {
  person: string;
  box: [number, number, number, number];
  gloves: boolean;
  hairnet: boolean;
  status: 'COMPLIANT' | 'VIOLATION' | 'PENDING';
}

interface LivePpe {
  name: string;
  confidence: number;
  box: [number, number, number, number];
}

interface LiveDetections {
  frame_width: number;
  frame_height: number;
  people: LivePerson[];
  ppe: LivePpe[];
}

interface LiveState {
  status: 'stopped' | 'starting' | 'running' | 'error';
  frame_number: number;
  detections: LiveDetections;
}

type Page = 'dashboard' | 'violations' | 'live';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './app.html',
  styleUrl: './app.css'
})
export class App implements OnInit, OnDestroy {

  constructor(private cdr: ChangeDetectorRef) {}

  currentPage: Page = 'dashboard';

  totalViolations = 0;
  totalRecords = 0;
  systemStatus = 'Connecting...';

  violations: Violation[] = [];
  loading = false;

  readonly apiBaseUrl = 'http://127.0.0.1:8000';
  readonly liveStreamUrl = `${this.apiBaseUrl}/api/live/stream`;

  liveStatus: LiveState['status'] = 'stopped';
  liveError = '';
  liveStarted = false;

  livePeople: LivePerson[] = [];
  livePpe: LivePpe[] = [];

  liveFrameWidth = 640;
  liveFrameHeight = 480;

  private dashboardRefreshId?: number;
  private liveRefreshId?: number;

  ngOnInit(): void {
    void this.loadDashboard();

    this.dashboardRefreshId = window.setInterval(() => {
      void this.loadDashboard();
    }, 5000);
  }

  ngOnDestroy(): void {
    if (this.dashboardRefreshId !== undefined) {
      window.clearInterval(this.dashboardRefreshId);
    }

    void this.stopLiveMonitoring();
  }

  setPage(page: Page): void {

    if (this.currentPage === 'live' && page !== 'live') {
      void this.stopLiveMonitoring();
    }

    this.currentPage = page;

    if (page === 'dashboard' || page === 'violations') {
      void this.loadDashboard();
    } else if (page === 'live') {
      void this.startLiveMonitoring();
    }
  }

  async loadDashboard(): Promise<void> {

    this.loading = true;

    try {
      const [statsResponse, violationsResponse] = await Promise.all([
        fetch(`${this.apiBaseUrl}/api/stats`),
        fetch(`${this.apiBaseUrl}/api/violations`)
      ]);

      if (!statsResponse.ok || !violationsResponse.ok) {
        throw new Error('Backend API request failed');
      }

      const stats: DashboardStats = await statsResponse.json();
      const records: Violation[] = await violationsResponse.json();

      this.violations = records.map(item => ({
        ...item,
        Date: item.Date ?? item.date ?? '',
        Time: item.Time ?? item.time ?? '',
        Person: item.Person ?? item.person ?? '',
        'Missing Equipment':
          item['Missing Equipment'] ?? item.missing_equipment ?? '',
        Status: item.Status ?? item.status ?? '',
        Snapshot: item.Snapshot ?? item.snapshot ?? '',
        snapshot_url: item.snapshot_url ?? null
      }));

      this.totalViolations = stats.total_violations;
      this.totalRecords = stats.total_records;
      this.systemStatus = 'Active';

      this.violations.sort((a, b) =>
        `${b.Date} ${b.Time}`.localeCompare(`${a.Date} ${a.Time}`)
      );

    } catch (error) {
      console.error('Dashboard loading error:', error);
      this.systemStatus = 'Disconnected';

    } finally {
      this.loading = false;
      this.cdr.markForCheck();
    }
  }

  async startLiveMonitoring(): Promise<void> {

    if (this.liveStarted) {
      return;
    }

    this.liveStarted = true;
    this.liveStatus = 'starting';
    this.liveError = '';

    try {
      const response = await fetch(
        `${this.apiBaseUrl}/api/live/start`,
        { method: 'POST' }
      );

      if (!response.ok) {
        throw new Error('Could not start the live detector.');
      }

      this.liveRefreshId = window.setInterval(() => {
        void this.loadLiveDetections();
      }, 500);

      await this.loadLiveDetections();

    } catch (error) {
      console.error('Live monitoring start error:', error);

      this.liveStarted = false;
      this.liveStatus = 'error';

      this.liveError =
        'Could not connect to the live detector. Check the backend and camera.';
    }
  }

  async stopLiveMonitoring(): Promise<void> {

    if (this.liveRefreshId !== undefined) {
      window.clearInterval(this.liveRefreshId);
      this.liveRefreshId = undefined;
    }

    const shouldStopBackend = this.liveStarted;

    this.liveStarted = false;
    this.livePeople = [];
    this.livePpe = [];
    this.liveStatus = 'stopped';
    this.liveError = '';

    if (!shouldStopBackend) {
      return;
    }

    try {
      const response = await fetch(
        `${this.apiBaseUrl}/api/live/stop`,
        { method: 'POST' }
      );

      if (!response.ok) {
        throw new Error(
          'The backend could not stop the live detector cleanly.'
        );
      }

    } catch (error) {
      console.error('Live monitoring stop error:', error);

      this.liveError =
        'The backend did not confirm that camera monitoring stopped.';
    }
  }

  snapshotUrl(item: Violation): string | null {
    return item.snapshot_url
      ? `${this.apiBaseUrl}${item.snapshot_url}`
      : null;
  }

  personLabelY(person: LivePerson): number {
    return Math.max(20, person.box[1] - 8);
  }

  ppeLabelY(item: LivePpe): number {
    return Math.max(16, item.box[1] - 5);
  }

  private async loadLiveDetections(): Promise<void> {

    if (!this.liveStarted) {
      return;
    }

    try {
      const response = await fetch(
        `${this.apiBaseUrl}/api/live/detections`
      );

      if (!response.ok) {
        throw new Error('Could not retrieve live detection data.');
      }

      const state: LiveState = await response.json();

      this.liveStatus = state.status;
      this.livePeople = state.detections.people;
      this.livePpe = state.detections.ppe;

      this.liveFrameWidth = state.detections.frame_width;
      this.liveFrameHeight = state.detections.frame_height;

      this.cdr.markForCheck();

      if (state.status === 'error' || state.status === 'stopped') {

        this.liveStarted = false;

        if (this.liveRefreshId !== undefined) {
          window.clearInterval(this.liveRefreshId);
          this.liveRefreshId = undefined;
        }

        this.liveStatus = 'error';

        this.liveError = state.status === 'error'
          ? 'The detector stopped unexpectedly. Check the backend console and camera.'
          : 'The live feed ended unexpectedly. Check the backend and camera.';
      }

    } catch (error) {
      console.error('Live detection polling error:', error);

      this.liveStarted = false;

      if (this.liveRefreshId !== undefined) {
        window.clearInterval(this.liveRefreshId);
        this.liveRefreshId = undefined;
      }

      this.liveStatus = 'error';
      this.liveError = 'Live detection data is unavailable.';

      this.cdr.markForCheck();
    }
  }
}
