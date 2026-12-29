// SPDX-License-Identifier: MIT OR Apache-2.0

use jiff::tz::TimeZone;
use jiff::Timestamp;
use petunia_db::{EnqueueRequestInput, PetuniaDb};
use serde_json::{json, Value};
use std::time::Duration;
use time::OffsetDateTime;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uuid::Uuid;

/// Parsed 5-field POSIX cron schedule (`minute hour day-of-month month day-of-week`).
/// Supports `*`, `*/step`, `a-b`, `a-b/step`, and comma-separated lists.
#[derive(Debug, Clone)]
pub struct CronSchedule {
    minutes: [bool; 60],
    hours: [bool; 24],
    days: [bool; 32], // 1..=31
    months: [bool; 13], // 1..=12
    weekdays: [bool; 7], // 0 = Sun .. 6 = Sat
    day_is_wild: bool,
    dow_is_wild: bool,
}

impl CronSchedule {
    pub fn parse(expr: &str) -> Result<Self, String> {
        let fields: Vec<&str> = expr.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(format!(
                "cron expression must have exactly 5 fields (got {})",
                fields.len()
            ));
        }
        let mut minutes = [false; 60];
        let mut hours = [false; 24];
        let mut days = [false; 32];
        let mut months = [false; 13];
        let mut weekdays = [false; 7];

        parse_field(fields[0], 0, 59, &mut minutes, false)?;
        parse_field(fields[1], 0, 23, &mut hours, false)?;
        parse_field(fields[2], 1, 31, &mut days, false)?;
        parse_field(fields[3], 1, 12, &mut months, false)?;
        parse_field(fields[4], 0, 7, &mut weekdays, true)?;

        Ok(Self {
            minutes,
            hours,
            days,
            months,
            weekdays,
            day_is_wild: fields[2] == "*",
            dow_is_wild: fields[4] == "*",
        })
    }

    /// Finds the first matching instant strictly AFTER `after` in the given IANA `timezone`
    /// (e.g. `America/Los_Angeles`), evaluating DST transitions cleanly via `jiff`.
    pub fn next_after(
        &self,
        after: OffsetDateTime,
        timezone: &str,
    ) -> Result<OffsetDateTime, String> {
        let tz = TimeZone::get(timezone)
            .map_err(|e| format!("invalid IANA timezone '{timezone}': {e}"))?;
        let start_unix = after.unix_timestamp();
        // Start at the next whole minute boundary strictly after `after`.
        let mut candidate_unix = start_unix - start_unix.rem_euclid(60) + 60;
        // Scan up to 366 days (527,040 minutes) bounded.
        for _ in 0..527_040 {
            let ts = Timestamp::from_second(candidate_unix)
                .map_err(|e| format!("timestamp overflow: {e}"))?;
            let zoned = ts.to_zoned_datetime(tz.clone());
            let month = zoned.month() as usize;
            let day = zoned.day() as usize;
            let hour = zoned.hour() as usize;
            let minute = zoned.minute() as usize;
            // jiff Weekday::to_sunday_zero_offset(): Sun=0 .. Sat=6
            let dow = zoned.weekday().to_sunday_zero_offset() as usize;

            if !self.months[month] {
                candidate_unix += 60;
                continue;
            }
            let day_ok = match (self.day_is_wild, self.dow_is_wild) {
                (true, true) => true,
                (false, true) => self.days[day],
                (true, false) => self.weekdays[dow],
                (false, false) => self.days[day] || self.weekdays[dow],
            };
            if day_ok && self.hours[hour] && self.minutes[minute] {
                return OffsetDateTime::from_unix_timestamp(candidate_unix)
                    .map_err(|e| format!("failed to convert unix timestamp: {e}"));
            }
            candidate_unix += 60;
        }
        Err("no matching cron fire time found within 1 year".into())
    }
}

fn parse_field(
    raw: &str,
    min: usize,
    max: usize,
    dest: &mut [bool],
    wrap_seven_to_zero: bool,
) -> Result<(), String> {
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err("empty cron list item".into());
        }
        let (range_part, step) = match part.split_once('/') {
            Some((r, s)) => {
                let st: usize = s
                    .parse()
                    .map_err(|_| format!("invalid cron step '{s}'"))?;
                if st == 0 {
                    return Err("cron step must be >= 1".into());
                }
                (r, st)
            }
            None => (part, 1),
        };
        let (start, end) = if range_part == "*" {
            (min, if wrap_seven_to_zero { 6 } else { max })
        } else if let Some((a, b)) = range_part.split_once('-') {
            let a_v: usize = a.parse().map_err(|_| format!("invalid cron bound '{a}'"))?;
            let b_v: usize = b.parse().map_err(|_| format!("invalid cron bound '{b}'"))?;
            if a_v < min || b_v > max || a_v > b_v {
                return Err(format!("cron range {a_v}-{b_v} out of bounds {min}..={max}"));
            }
            (a_v, b_v)
        } else {
            let v: usize = range_part
                .parse()
                .map_err(|_| format!("invalid cron value '{range_part}'"))?;
            if v < min || v > max {
                return Err(format!("cron value {v} out of bounds {min}..={max}"));
            }
            (v, v)
        };
        let mut cur = start;
        while cur <= end {
            let idx = if wrap_seven_to_zero && cur == 7 { 0 } else { cur };
            dest[idx] = true;
            cur = cur.saturating_add(step);
        }
    }
    if !dest.iter().any(|&v| v) {
        return Err(format!("cron field '{raw}' matched no values"));
    }
    Ok(())
}

/// Multi-replica claim-based Cron scheduler (`SPEC.md` §8.1).
/// Uses `scheduled_jobs` + `FOR UPDATE SKIP LOCKED` + `UNIQUE (job_id, scheduled_for)` so
/// multiple replicas never double-fire a scheduled slot!
pub struct CronSchedulerWorker {
    db: PetuniaDb,
    worker_id: String,
    tick_interval: Duration,
}

impl CronSchedulerWorker {
    pub fn new(db: PetuniaDb, worker_id: impl Into<String>, tick_interval: Duration) -> Self {
        Self {
            db,
            worker_id: worker_id.into(),
            tick_interval,
        }
    }

    /// Evaluates due scheduled jobs at `now` and atomically fires each due slot at most once.
    pub async fn tick_at(&self, now: OffsetDateTime) -> Result<usize, String> {
        let jobs = self
            .db
            .list_due_scheduled_jobs(now, 100)
            .await
            .map_err(|e| e.to_string())?;
        let mut fired = 0usize;

        for job in jobs {
            let sched = match CronSchedule::parse(&job.cron_expression) {
                Ok(s) => s,
                Err(e) => {
                    warn!(job_id = %job.job_id, error = %e, "invalid cron expression; skipping");
                    continue;
                }
            };
            let scheduled_for = match job.next_run_at {
                Some(t) if t <= now => t,
                Some(_) => continue,
                None => {
                    // Initialize `next_run_at` cleanly without firing retroactively.
                    if let Ok(first) = sched.next_after(now, &job.timezone) {
                        let _ = self
                            .db
                            .upsert_scheduled_job(
                                &job.job_id,
                                &job.name,
                                &job.cron_expression,
                                &job.timezone,
                                &job.user_email,
                                &job.prompt_payload,
                                job.enabled,
                                Some(first),
                            )
                            .await;
                    }
                    continue;
                }
            };

            let following = sched.next_after(now.max(scheduled_for), &job.timezone)?;
            let prompt_text = job
                .prompt_payload
                .get("message")
                .or_else(|| job.prompt_payload.get("prompt"))
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| job.prompt_payload.to_string());
            let slot_ts = scheduled_for.unix_timestamp();
            let source_message_id = format!("cron:{}:{slot_ts}", job.job_id);
            let request_id = format!("req_cron_{}", Uuid::now_v7().simple());
            let capture = json!({
                "transport": "cron",
                "job_id": job.job_id,
                "job_name": job.name,
                "scheduled_for_unix": slot_ts,
                "timezone": job.timezone,
            });

            match self
                .db
                .claim_and_fire_scheduled_slot(
                    &job.job_id,
                    scheduled_for,
                    following,
                    &self.worker_id,
                    EnqueueRequestInput {
                        request_id,
                        channel: "cron".to_string(),
                        source_message_id,
                        external_conversation_key: format!("cron:{}", job.job_id),
                        user_email: job.user_email.clone(),
                        subject: Some(job.name.clone()),
                        source_capture: capture,
                        initial_user_message: prompt_text,
                        ingested_untrusted_external: false,
                        priority: 0,
                    },
                )
                .await
            {
                Ok(Some(req_id)) => {
                    fired += 1;
                    info!(job_id = %job.job_id, request_id = %req_id, "fired scheduled cron job");
                }
                Ok(None) => {}
                Err(e) => {
                    warn!(job_id = %job.job_id, error = %e, "failed to fire scheduled job slot");
                }
            }
        }
        Ok(fired)
    }

    pub async fn run_until_shutdown(self, shutdown: CancellationToken) -> Result<(), String> {
        let mut ticker = tokio::time::interval(self.tick_interval.max(Duration::from_secs(1)));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => return Ok(()),
                _ = ticker.tick() => {
                    if let Err(e) = self.tick_at(OffsetDateTime::now_utc()).await {
                        warn!(error = %e, "cron scheduler tick failed");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cron_parser_evaluates_pacific_timezone_schedules() {
        let sched = CronSchedule::parse("30 9 * * 1-5").unwrap();
        // 2026-12-28T16:00:00Z == 08:00 PST (Monday)
        let base = OffsetDateTime::from_unix_timestamp(1_798_473_600).unwrap();
        let next = sched.next_after(base, "America/Los_Angeles").unwrap();
        // 09:30 PST == 17:30 UTC == base + 90 minutes
        assert_eq!(next.unix_timestamp(), base.unix_timestamp() + 90 * 60);
    }
}
