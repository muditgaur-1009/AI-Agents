#!/usr/bin/env python3
"""
Mobile Accelerometer and Sensor Data Management Agent using LangGraph
Handles multiple sensor types, data processing, and intelligent analysis
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np
from collections import deque
import sqlite3

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.graph.message import AnyMessage, add_messages
from typing_extensions import Annotated, TypedDict

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SensorType(Enum):
    ACCELEROMETER = "accelerometer"
    GYROSCOPE = "gyroscope"
    MAGNETOMETER = "magnetometer"
    GPS = "gps"
    PRESSURE = "pressure"
    TEMPERATURE = "temperature"
    LIGHT = "light"
    PROXIMITY = "proximity"

@dataclass
class SensorReading:
    sensor_type: SensorType
    timestamp: datetime
    values: Dict[str, float]
    accuracy: Optional[float] = None
    raw_data: Optional[Dict] = None

@dataclass
class AnalysisResult:
    activity_type: str
    confidence: float
    patterns: List[str]
    anomalies: List[str]
    recommendations: List[str]

class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    sensor_data: List[SensorReading]
    current_analysis: Optional[AnalysisResult]
    data_buffer: Dict[str, deque]
    system_status: str
    user_query: Optional[str]

class SensorDataManager:
    """Manages sensor data collection, storage, and basic processing"""
    
    def __init__(self, db_path: str = "sensor_data.db"):
        self.db_path = db_path
        self.data_buffers = {sensor.value: deque(maxlen=1000) for sensor in SensorType}
        self.init_database()
        
    def init_database(self):
        """Initialize SQLite database for sensor data storage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sensor_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_type TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                x_value REAL,
                y_value REAL,
                z_value REAL,
                additional_data TEXT,
                accuracy REAL
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_reading(self, reading: SensorReading) -> bool:
        """Add a sensor reading to buffer and database"""
        try:
            # Add to in-memory buffer
            self.data_buffers[reading.sensor_type.value].append(reading)
            
            # Store in database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            values = reading.values
            cursor.execute('''
                INSERT INTO sensor_readings 
                (sensor_type, timestamp, x_value, y_value, z_value, additional_data, accuracy)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                reading.sensor_type.value,
                reading.timestamp.isoformat(),
                values.get('x', None),
                values.get('y', None),
                values.get('z', None),
                json.dumps(reading.raw_data) if reading.raw_data else None,
                reading.accuracy
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            logger.error(f"Error adding sensor reading: {e}")
            return False
    
    def get_recent_readings(self, sensor_type: SensorType, 
                          minutes: int = 5) -> List[SensorReading]:
        """Get recent readings for a specific sensor type"""
        buffer = self.data_buffers[sensor_type.value]
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        return [reading for reading in buffer 
                if reading.timestamp >= cutoff_time]

class SensorAnalyzer:
    """Analyzes sensor data patterns and detects activities"""
    
    def __init__(self):
        self.activity_thresholds = {
            'walking': {'accel_magnitude': (8, 12), 'frequency': (1.5, 2.5)},
            'running': {'accel_magnitude': (12, 20), 'frequency': (2.5, 4)},
            'stationary': {'accel_magnitude': (0, 2), 'frequency': (0, 0.5)},
            'driving': {'accel_magnitude': (2, 8), 'gyro_stability': True}
        }
    
    def analyze_accelerometer_data(self, readings: List[SensorReading]) -> Dict:
        """Analyze accelerometer data for activity detection"""
        if not readings:
            return {'activity': 'unknown', 'confidence': 0}
        
        # Calculate magnitude of acceleration
        magnitudes = []
        for reading in readings:
            if 'x' in reading.values and 'y' in reading.values and 'z' in reading.values:
                mag = np.sqrt(reading.values['x']**2 + 
                            reading.values['y']**2 + 
                            reading.values['z']**2)
                magnitudes.append(mag)
        
        if not magnitudes:
            return {'activity': 'unknown', 'confidence': 0}
        
        avg_magnitude = np.mean(magnitudes)
        std_magnitude = np.std(magnitudes)
        
        # Simple frequency analysis
        if len(magnitudes) > 10:
            fft = np.fft.fft(magnitudes)
            freqs = np.fft.fftfreq(len(magnitudes), 1/20)  # Assuming 20Hz sampling
            dominant_freq = abs(freqs[np.argmax(np.abs(fft[1:len(fft)//2]))])
        else:
            dominant_freq = 0
        
        # Activity classification
        for activity, thresholds in self.activity_thresholds.items():
            mag_range = thresholds['accel_magnitude']
            freq_range = thresholds['frequency']
            
            if (mag_range[0] <= avg_magnitude <= mag_range[1] and
                freq_range[0] <= dominant_freq <= freq_range[1]):
                confidence = min(0.9, 0.5 + (std_magnitude / avg_magnitude))
                return {
                    'activity': activity,
                    'confidence': confidence,
                    'avg_magnitude': avg_magnitude,
                    'dominant_frequency': dominant_freq
                }
        
        return {
            'activity': 'unknown',
            'confidence': 0.3,
            'avg_magnitude': avg_magnitude,
            'dominant_frequency': dominant_freq
        }
    
    def detect_anomalies(self, readings: List[SensorReading]) -> List[str]:
        """Detect anomalies in sensor data"""
        anomalies = []
        
        if not readings:
            return anomalies
        
        # Check for sudden spikes
        magnitudes = []
        for reading in readings:
            if all(k in reading.values for k in ['x', 'y', 'z']):
                mag = np.sqrt(sum(reading.values[k]**2 for k in ['x', 'y', 'z']))
                magnitudes.append(mag)
        
        if magnitudes:
            mean_mag = np.mean(magnitudes)
            std_mag = np.std(magnitudes)
            threshold = mean_mag + 3 * std_mag
            
            spikes = [mag for mag in magnitudes if mag > threshold]
            if spikes:
                anomalies.append(f"Detected {len(spikes)} acceleration spikes")
        
        # Check data gaps
        if len(readings) > 1:
            timestamps = [r.timestamp for r in readings]
            gaps = [(timestamps[i+1] - timestamps[i]).total_seconds() 
                   for i in range(len(timestamps)-1)]
            large_gaps = [gap for gap in gaps if gap > 5.0]  # 5 second gaps
            
            if large_gaps:
                anomalies.append(f"Detected {len(large_gaps)} data gaps")
        
        return anomalies

class SensorAgent:
    """Main agent class using LangGraph for sensor data management"""
    
    def __init__(self):
        self.data_manager = SensorDataManager()
        self.analyzer = SensorAnalyzer()
        self.graph = self.create_graph()
    
    def create_graph(self) -> StateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("collect_data", self.collect_sensor_data)
        workflow.add_node("analyze_data", self.analyze_sensor_data)
        workflow.add_node("process_query", self.process_user_query)
        workflow.add_node("generate_response", self.generate_response)
        
        # Add edges
        workflow.add_edge("collect_data", "analyze_data")
        workflow.add_edge("analyze_data", "process_query")
        workflow.add_edge("process_query", "generate_response")
        workflow.add_edge("generate_response", END)
        
        # Set entry point
        workflow.set_entry_point("collect_data")
        
        return workflow.compile()
    
    async def collect_sensor_data(self, state: AgentState) -> Dict:
        """Node: Collect recent sensor data"""
        logger.info("Collecting sensor data...")
        
        # Get recent accelerometer data
        accel_data = self.data_manager.get_recent_readings(
            SensorType.ACCELEROMETER, minutes=1
        )
        
        # Get other sensor data if available
        all_sensor_data = []
        for sensor_type in SensorType:
            recent_data = self.data_manager.get_recent_readings(sensor_type, minutes=1)
            all_sensor_data.extend(recent_data)
        
        return {
            **state,
            "sensor_data": all_sensor_data,
            "system_status": "data_collected"
        }
    
    async def analyze_sensor_data(self, state: AgentState) -> Dict:
        """Node: Analyze collected sensor data"""
        logger.info("Analyzing sensor data...")
        
        sensor_data = state.get("sensor_data", [])
        
        # Separate data by sensor type
        accel_readings = [r for r in sensor_data 
                         if r.sensor_type == SensorType.ACCELEROMETER]
        
        # Analyze accelerometer data
        accel_analysis = self.analyzer.analyze_accelerometer_data(accel_readings)
        anomalies = self.analyzer.detect_anomalies(accel_readings)
        
        # Generate analysis result
        analysis_result = AnalysisResult(
            activity_type=accel_analysis.get('activity', 'unknown'),
            confidence=accel_analysis.get('confidence', 0),
            patterns=[f"Average magnitude: {accel_analysis.get('avg_magnitude', 0):.2f}",
                     f"Dominant frequency: {accel_analysis.get('dominant_frequency', 0):.2f} Hz"],
            anomalies=anomalies,
            recommendations=self.generate_recommendations(accel_analysis, anomalies)
        )
        
        return {
            **state,
            "current_analysis": analysis_result,
            "system_status": "analysis_complete"
        }
    
    async def process_user_query(self, state: AgentState) -> Dict:
        """Node: Process user query about sensor data"""
        logger.info("Processing user query...")
        
        query = state.get("user_query", "")
        analysis = state.get("current_analysis")
        
        # Simple query processing (could be enhanced with NLP)
        if not query:
            query = "What is my current activity status?"
        
        return {
            **state,
            "user_query": query,
            "system_status": "query_processed"
        }
    
    async def generate_response(self, state: AgentState) -> Dict:
        """Node: Generate response based on analysis and query"""
        logger.info("Generating response...")
        
        analysis = state.get("current_analysis")
        query = state.get("user_query", "")
        
        if not analysis:
            response = "No sensor data analysis available."
        else:
            response = self.format_analysis_response(analysis, query)
        
        return {
            **state,
            "system_status": "response_generated",
            "messages": [{"role": "assistant", "content": response}]
        }
    
    def generate_recommendations(self, analysis: Dict, anomalies: List[str]) -> List[str]:
        """Generate recommendations based on analysis"""
        recommendations = []
        
        activity = analysis.get('activity', 'unknown')
        confidence = analysis.get('confidence', 0)
        
        if confidence < 0.5:
            recommendations.append("Consider calibrating sensors for better accuracy")
        
        if activity == 'stationary':
            recommendations.append("Consider taking a short walk for better health")
        elif activity == 'running':
            recommendations.append("Great exercise! Stay hydrated")
        elif activity == 'walking':
            recommendations.append("Good activity level maintained")
        
        if anomalies:
            recommendations.append("Check for any unusual activities causing sensor anomalies")
        
        return recommendations
    
    def format_analysis_response(self, analysis: AnalysisResult, query: str) -> str:
        """Format the analysis into a readable response"""
        response = f"""
🎯 Activity Analysis Report

Current Activity: {analysis.activity_type.title()}
Confidence Level: {analysis.confidence:.1%}

📊 Data Patterns:
{chr(10).join(f"• {pattern}" for pattern in analysis.patterns)}

🔍 Anomalies Detected:
{chr(10).join(f"• {anomaly}" for anomaly in analysis.anomalies) if analysis.anomalies else "• None detected"}

💡 Recommendations:
{chr(10).join(f"• {rec}" for rec in analysis.recommendations)}

Query: "{query}"
Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """.strip()
        
        return response
    
    def simulate_sensor_data(self, duration_seconds: int = 10):
        """Simulate sensor data for testing"""
        import random
        import time
        
        logger.info(f"Simulating sensor data for {duration_seconds} seconds...")
        
        start_time = datetime.now()
        
        for i in range(duration_seconds * 10):  # 10 Hz sampling rate
            # Simulate accelerometer data (walking pattern)
            base_accel = 9.8  # Gravity
            walk_freq = 2.0   # 2 Hz walking frequency
            
            current_time = datetime.now()
            time_offset = (current_time - start_time).total_seconds()
            
            # Add walking pattern
            walking_component = 2.0 * np.sin(2 * np.pi * walk_freq * time_offset)
            
            reading = SensorReading(
                sensor_type=SensorType.ACCELEROMETER,
                timestamp=current_time,
                values={
                    'x': random.gauss(walking_component, 0.5),
                    'y': random.gauss(0.2, 0.3),
                    'z': random.gauss(base_accel, 0.4)
                },
                accuracy=0.95
            )
            
            self.data_manager.add_reading(reading)
            time.sleep(0.1)  # 10 Hz
    
    async def run_analysis(self, user_query: str = None) -> str:
        """Run the complete analysis workflow"""
        initial_state = AgentState(
            messages=[],
            sensor_data=[],
            current_analysis=None,
            data_buffer={},
            system_status="initialized",
            user_query=user_query
        )
        
        # Run the graph
        result = await self.graph.ainvoke(initial_state)
        
        # Extract the response
        messages = result.get("messages", [])
        if messages:
            return messages[-1]["content"]
        else:
            return "Analysis completed but no response generated."

# Example usage and testing
async def main():
    """Main function to demonstrate the sensor agent"""
    
    # Create the sensor agent
    agent = SensorAgent()
    
    # Simulate some sensor data
    print("🔄 Simulating sensor data...")
    agent.simulate_sensor_data(duration_seconds=5)
    
    # Run analysis with different queries
    queries = [
        "What is my current activity?",
        "Are there any anomalies in my sensor data?",
        "Give me a health recommendation",
        None  # Default query
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query if query else 'Default analysis'}")
        print(f"{'='*60}")
        
        response = await agent.run_analysis(query)
        print(response)
        
        # Wait a bit before next analysis
        await asyncio.sleep(1)

if __name__ == "__main__":
    # Install required packages:
    # pip install langgraph numpy sqlite3
    
    print("🚀 Starting Mobile Sensor Data Management Agent")
    print("📱 This agent manages accelerometer and other sensor data using LangGraph")
    
    # Run the main demo
    asyncio.run(main())