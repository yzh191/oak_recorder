
record_ids = 7:10;
figure(); tiledlayout('vertical')
for r = record_ids
    nexttile;
    data = readtable(...
        sprintf("processed_recordings/people_detections_%i.csv", ...
        r));
    plot(data.timestamp_sec, data.distance_m)
end
xlabel("Time (s)")
ylabel("Distance (m)")