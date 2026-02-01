#!/bin/bash
#
# Power Consumption Monitoring Script for LLM Benchmarks
# Measures GPU power usage during inference
#
# Usage:
#   ./run_power_monitor.sh                    # Just monitor power
#   ./run_power_monitor.sh -o power.csv       # Save to CSV
#   ./run_power_monitor.sh -c "./run_benchmark.sh -m model.gguf"  # Run command while monitoring
#

set -e

# Default values
OUTPUT_FILE=""
COMMAND=""
INTERVAL=0.1  # 100ms sampling interval
DURATION=0     # 0 = until Ctrl+C or command completes

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -o, --output FILE     Save power data to CSV file"
    echo "  -c, --command CMD     Run command while monitoring power"
    echo "  -i, --interval SEC    Sampling interval in seconds (default: 0.1)"
    echo "  -d, --duration SEC    Duration to monitor (default: until Ctrl+C)"
    echo "  -h, --help            Show this help"
    echo ""
    echo "Examples:"
    echo "  $0                                    # Monitor until Ctrl+C"
    echo "  $0 -o power.csv -d 60                 # Monitor for 60 seconds"
    echo "  $0 -c './run_benchmark.sh -m model.gguf -n 5' -o power.csv"
    echo ""
    echo "Output columns:"
    echo "  timestamp, power_W, gpu_util_%, mem_used_MB, mem_total_MB, temp_C"
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -o|--output)
            OUTPUT_FILE="$2"
            shift 2
            ;;
        -c|--command)
            COMMAND="$2"
            shift 2
            ;;
        -i|--interval)
            INTERVAL="$2"
            shift 2
            ;;
        -d|--duration)
            DURATION="$2"
            shift 2
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Check nvidia-smi
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}Error: nvidia-smi not found. Is NVIDIA driver installed?${NC}"
    exit 1
fi

# Get GPU info
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  GPU Power Monitor${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "GPU:      ${GREEN}$GPU_NAME${NC}"
echo -e "Interval: ${GREEN}${INTERVAL}s${NC}"
if [ -n "$OUTPUT_FILE" ]; then
    echo -e "Output:   ${GREEN}$OUTPUT_FILE${NC}"
fi
if [ -n "$COMMAND" ]; then
    echo -e "Command:  ${GREEN}$COMMAND${NC}"
fi
echo ""

# Initialize CSV file
if [ -n "$OUTPUT_FILE" ]; then
    echo "timestamp,elapsed_s,power_W,gpu_util_pct,mem_used_MB,mem_total_MB,temp_C" > "$OUTPUT_FILE"
fi

# Arrays to store data for summary
declare -a POWER_DATA
declare -a UTIL_DATA

# Cleanup function
cleanup() {
    echo ""
    echo -e "${YELLOW}Stopping power monitor...${NC}"
    
    # Kill background command if running
    if [ -n "$CMD_PID" ] && kill -0 $CMD_PID 2>/dev/null; then
        kill $CMD_PID 2>/dev/null || true
    fi
    
    # Print summary
    if [ ${#POWER_DATA[@]} -gt 0 ]; then
        echo ""
        echo -e "${BLUE}========================================${NC}"
        echo -e "${BLUE}  POWER SUMMARY${NC}"
        echo -e "${BLUE}========================================${NC}"
        
        # Calculate statistics using awk
        STATS=$(printf '%s\n' "${POWER_DATA[@]}" | awk '
            BEGIN { min=999999; max=0; sum=0; count=0 }
            { 
                sum += $1; count++; 
                if ($1 < min) min = $1;
                if ($1 > max) max = $1;
            }
            END { 
                if (count > 0) {
                    avg = sum / count;
                    printf "%.1f %.1f %.1f %.1f %d", min, max, avg, sum, count
                }
            }
        ')
        
        if [ -n "$STATS" ]; then
            read MIN MAX AVG TOTAL COUNT <<< "$STATS"
            DURATION_ACTUAL=$(echo "$COUNT * $INTERVAL" | bc)
            ENERGY=$(echo "$AVG * $DURATION_ACTUAL / 3600" | bc -l 2>/dev/null || echo "N/A")
            
            echo -e "Samples:      ${GREEN}$COUNT${NC}"
            echo -e "Duration:     ${GREEN}${DURATION_ACTUAL}s${NC}"
            echo -e "Power Min:    ${GREEN}${MIN} W${NC}"
            echo -e "Power Max:    ${GREEN}${MAX} W${NC}"
            echo -e "Power Avg:    ${GREEN}${AVG} W${NC}"
            if [ "$ENERGY" != "N/A" ]; then
                printf "Energy:       ${GREEN}%.4f Wh${NC}\n" "$ENERGY"
            fi
        fi
        
        # GPU utilization stats
        UTIL_STATS=$(printf '%s\n' "${UTIL_DATA[@]}" | awk '
            BEGIN { sum=0; count=0 }
            { sum += $1; count++ }
            END { if (count > 0) printf "%.1f", sum / count }
        ')
        if [ -n "$UTIL_STATS" ]; then
            echo -e "Avg GPU Util: ${GREEN}${UTIL_STATS}%${NC}"
        fi
        
        echo -e "${BLUE}========================================${NC}"
        
        if [ -n "$OUTPUT_FILE" ]; then
            echo -e "\nData saved to: ${GREEN}$OUTPUT_FILE${NC}"
        fi
    fi
    
    exit 0
}

trap cleanup SIGINT SIGTERM

# Start background command if specified
if [ -n "$COMMAND" ]; then
    echo -e "${YELLOW}Starting command in background...${NC}"
    eval "$COMMAND" &
    CMD_PID=$!
    echo -e "Command PID: ${GREEN}$CMD_PID${NC}"
    echo ""
fi

# Print header
echo -e "${GREEN}Monitoring power (Ctrl+C to stop)...${NC}"
echo ""
printf "%-12s | %8s | %8s | %10s | %8s\n" "Time" "Power(W)" "GPU(%)" "Mem(MB)" "Temp(C)"
echo "-------------|----------|----------|------------|--------"

START_TIME=$(date +%s.%N)
SAMPLE_COUNT=0

# Main monitoring loop
while true; do
    # Check if command finished
    if [ -n "$CMD_PID" ] && ! kill -0 $CMD_PID 2>/dev/null; then
        echo ""
        echo -e "${GREEN}Command completed.${NC}"
        cleanup
    fi
    
    # Check duration limit
    if [ "$DURATION" -gt 0 ]; then
        ELAPSED=$(echo "$(date +%s.%N) - $START_TIME" | bc)
        if (( $(echo "$ELAPSED > $DURATION" | bc -l) )); then
            echo ""
            echo -e "${GREEN}Duration reached.${NC}"
            cleanup
        fi
    fi
    
    # Query GPU stats
    STATS=$(nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used,memory.total,temperature.gpu \
            --format=csv,noheader,nounits 2>/dev/null | head -1)
    
    if [ -n "$STATS" ]; then
        TIMESTAMP=$(date +%H:%M:%S.%2N)
        ELAPSED=$(echo "$(date +%s.%N) - $START_TIME" | bc)
        
        # Parse values
        POWER=$(echo "$STATS" | cut -d',' -f1 | tr -d ' ')
        GPU_UTIL=$(echo "$STATS" | cut -d',' -f2 | tr -d ' ')
        MEM_USED=$(echo "$STATS" | cut -d',' -f3 | tr -d ' ')
        MEM_TOTAL=$(echo "$STATS" | cut -d',' -f4 | tr -d ' ')
        TEMP=$(echo "$STATS" | cut -d',' -f5 | tr -d ' ')
        
        # Store for summary
        POWER_DATA+=("$POWER")
        UTIL_DATA+=("$GPU_UTIL")
        
        # Print row
        printf "%-12s | %8.1f | %8s | %10s | %8s\n" "$TIMESTAMP" "$POWER" "$GPU_UTIL" "$MEM_USED" "$TEMP"
        
        # Save to CSV
        if [ -n "$OUTPUT_FILE" ]; then
            printf "%.3f,%.1f,%s,%s,%s,%s\n" "$ELAPSED" "$POWER" "$GPU_UTIL" "$MEM_USED" "$MEM_TOTAL" "$TEMP" >> "$OUTPUT_FILE"
        fi
        
        SAMPLE_COUNT=$((SAMPLE_COUNT + 1))
    fi
    
    sleep "$INTERVAL"
done
