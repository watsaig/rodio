//! Simple benchmark for channels (MPSC, kanal, rtrb) used for microphone data acquisition.
//! Based on https://github.com/fereidani/rust-channel-benchmarks/blob/main/mpsc.rs

use divan::counter::ItemsCount;
use divan::Bencher;
use rodio::Sample;
use rtrb::PopError;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

const CHANNELS: u32 = 2;
const SAMPLE_RATE: u32 = 48_000;
const BATCH_SIZES: &[usize] = &[256, 512, 1024];
const SAMPLE_COUNT: u32 = 1000;

#[inline]
fn mic_queue_capacity() -> usize {
    CHANNELS as usize * SAMPLE_RATE as usize / 10
}

#[inline]
fn sample_at(i: usize) -> Sample {
    ((i % 4096) as Sample) * 0.0001
}

#[divan::bench(sample_count = SAMPLE_COUNT, args = BATCH_SIZES)]
fn mpsc_sync_channel(bencher: Bencher, batch_samples: usize) {
    let cap = mic_queue_capacity();
    let (tx, rx) = std::sync::mpsc::sync_channel::<Sample>(cap);

    let producer = thread::spawn(move || {
        let mut i = 0usize;
        loop {
            if tx.send(sample_at(i)).is_err() {
                break;
            }
            i += 1;
        }
    });

    bencher
        .counter(ItemsCount::new(batch_samples as u32))
        .bench_local(move || {
            for _ in 0..batch_samples {
                let s = rx.recv().unwrap();
                divan::black_box(s);
            }
        });

    producer.join().unwrap();
}

#[divan::bench(sample_count = SAMPLE_COUNT, args = BATCH_SIZES)]
fn kanal_bounded(bencher: Bencher, batch_samples: usize) {
    let cap = mic_queue_capacity();
    let (tx, rx) = kanal::bounded::<Sample>(cap);

    let producer = thread::spawn(move || {
        let mut i = 0;
        loop {
            if tx.send(sample_at(i)).is_err() {
                break;
            }
            i += 1;
        }
    });

    bencher
        .counter(ItemsCount::new(batch_samples as u32))
        .bench_local(move || {
            for _ in 0..batch_samples {
                let s = rx.recv().unwrap();
                divan::black_box(s);
            }
        });

    producer.join().unwrap();
}

#[divan::bench(sample_count = SAMPLE_COUNT, args = BATCH_SIZES)]
fn rtrb_in_spin_loop(bencher: Bencher, batch_samples: usize) {
    let cap = mic_queue_capacity();

    let done = Arc::new(AtomicBool::new(false));
    let done_prod = done.clone();
    let (mut producer, mut consumer) = rtrb::RingBuffer::<Sample>::new(cap);

    let producer_handle = thread::spawn(move || {
        let mut i = 0usize;
        loop {
            let s = sample_at(i);
            if producer.push(s).is_err() {
                break;
            }
            i += 1;
            if done_prod.load(Ordering::Acquire) {
                return;
            }
        }
    });

    bencher
        .counter(ItemsCount::new(batch_samples as u32))
        .bench_local(move || {
            for _ in 0..batch_samples {
                loop {
                    match consumer.pop() {
                        Ok(s) => {
                            divan::black_box(s);
                            break;
                        }
                        Err(PopError::Empty) => std::hint::spin_loop(),
                    }
                }
            }
        });

    done.store(true, Ordering::Release);
    producer_handle.join().unwrap();
}

fn main() {
    divan::main();
}
